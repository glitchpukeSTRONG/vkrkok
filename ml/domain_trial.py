"""Сравнение моделей образовательной ценности с разделением по доменным группам."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from app.features import features, sufficient
from app.models import ModelAdapter, current_dir
from ml.education_experiment import MARKERS, digest, score

SEED = 42
BUDGET_SECONDS = 14400
CHUNK = 160
TECH = r"(?u)(?:\b(?:c\+\+|[cf]#)(?!\w)|(?<!\w)\.[a-z][a-z0-9]+|\b\w+\b)"


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def shard(root, split, manifest):
    path = root / (split + ".json")
    if digest(path) != manifest["files"][path.name]:
        raise ValueError(f"Изменилась контрольная сумма {split}")
    rows = load(path)
    assert {r["label"] for r in rows} == {0, 1}
    assert {r["host"] for r in rows} == set(manifest["hosts"][split])
    return rows


def targets(rows):
    return np.array([r["label"] for r in rows], dtype=int)


def content(rows):
    return np.array(
        [int(sum(bool(rule.search(row["text"])) for rule in MARKERS) >= 2) for row in rows]
    )


def texts(rows):
    return [f"{row['title']}\n{row['headings']}\n{row['text']}" for row in rows]


def create_transforms():
    word = dict(
        ngram_range=(1, 2), max_features=20000, min_df=2, sublinear_tf=True, dtype=np.float32
    )
    return {
        "word": TfidfVectorizer(**word),
        "technical_word": TfidfVectorizer(**word, token_pattern=TECH),
        "char": TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=32000,
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32,
        ),
    }


def lexical_matrices(rows, vectorizers, fit=False):
    strings = texts(rows)
    features = {
        kind: (vec.fit_transform(strings) if fit else vec.transform(strings))
        for kind, vec in vectorizers.items()
    }
    features["hybrid"] = hstack([features["technical_word"], features["char"]], format="csr")
    return features


class Semantic:
    def __init__(self, path, arm, provenance):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.arm = arm
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.provenance = provenance
        for filename, meta in provenance["files"].items():
            with (path / filename).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != meta["sha256"]:
                    raise ValueError(f"Контрольная сумма энкодера не совпала: {arm}/{filename}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 6
        opts.inter_op_num_threads = 1
        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(
            str(path / provenance.get("graph_file", "model.onnx")),
            sess_options=opts,
            providers=providers,
        )
        self.backend = self.session.get_providers()[0]
        self.inputs = {value.name for value in self.session.get_inputs()}
        output = next(
            (value for value in self.session.get_outputs() if value.name == "last_hidden_state"),
            None,
        )
        if output is None:
            dims = {384, 768}
            output = next(
                (
                    value
                    for value in self.session.get_outputs()
                    if len(value.shape) == 3 and value.shape[-1] in dims
                ),
                None,
            )
        if output is None:
            raise ValueError(f"{arm} не предоставляет скрытое состояние токенов")
        self.output = output.name
        specials = (
            ("<s>", "</s>", "<pad>")
            if self.tokenizer.token_to_id("<s>") is not None
            else ("[CLS]", "[SEP]", "[PAD]")
        )
        self.start, self.end, self.pad = (self.tokenizer.token_to_id(token) for token in specials)
        assert all(isinstance(value, int) for value in (self.start, self.end, self.pad))
        self.prefix = (
            self.tokenizer.encode("passage: ", add_special_tokens=False).ids if arm == "e5" else []
        )

    def batch(self, windows):
        length = max(map(len, windows))
        tokens = np.full((len(windows), length), self.pad, dtype=np.int64)
        mask = np.zeros_like(tokens)
        for i, ids in enumerate(windows):
            tokens[i, : len(ids)] = ids
            mask[i, : len(ids)] = 1
        values = {
            "input_ids": tokens,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(tokens),
        }
        output = self.session.run([self.output], {key: values[key] for key in self.inputs})[0]
        pooled = (output * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        norm = np.maximum(1e-10, np.linalg.norm(pooled, axis=1, keepdims=True))
        return (pooled / norm).astype(np.float32)

    def embed(self, rows):
        ids = self.tokenizer.encode_batch(texts(rows), add_special_tokens=False)
        windows, page_index = [], []
        limit = CHUNK - len(self.prefix) - 2
        for i, encoded in enumerate(ids):
            chunks = (
                (encoded.ids[:limit], encoded.ids[-limit:])
                if len(encoded.ids) > limit
                else (encoded.ids,)
            )
            for chunk in chunks:
                page_index.append(i)
                windows.append([self.start, *self.prefix, *chunk, self.end])
        result = np.vstack(
            [self.batch(windows[start : start + 12]) for start in range(0, len(windows), 12)]
        )
        average = np.zeros((len(rows), result.shape[1]), dtype=np.float32)
        np.add.at(average, page_index, result)
        norm = np.maximum(1e-10, np.linalg.norm(average, axis=1, keepdims=True))
        return average / norm


def choose_threshold(y, values, nominal):
    points = np.unique(np.r_[nominal, np.quantile(values, np.linspace(0, 1, 101))])
    candidates = [(float(point), score(y, (values >= point).astype(int))) for point in points]
    return max(
        candidates,
        key=lambda x: (x[1]["macro_f1"], x[1]["balanced_accuracy"], -abs(x[0] - nominal)),
    )


def estimator(kind, c, balance):
    settings = dict(
        C=c, class_weight="balanced" if balance else None, random_state=SEED, max_iter=1600
    )
    return LogisticRegression(**settings) if kind == "lr" else LinearSVC(dual="auto", **settings)


def coefficients(model, values):
    return (
        model.predict_proba(values)[:, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(values)
    )


def fit(data, output, checkpoints, budget):
    start = perf_counter()
    manifest = load(data / "split_manifest.json")
    groups = list(manifest["hosts"].values())
    if len(set().union(*map(set, groups))) != sum(map(len, groups)):
        raise ValueError("Доменная группа присутствует в нескольких разбиениях")
    if (output / "validation_freeze.json").exists():
        raise FileExistsError("Выбор уже зафиксирован в данном каталоге")
    train, validate = (shard(data, part, manifest) for part in ("train", "validation"))
    yt, yv = targets(train), targets(validate)
    majority = int(np.bincount(yt).argmax())
    vec = create_transforms()
    train_x, val_x = lexical_matrices(train, vec, fit=True), lexical_matrices(validate, vec)
    timings, checkpoint_info = {}, {}
    if checkpoints:
        metadata = load(checkpoints / "manifest.json")
        for name, source in metadata.items():
            stamp = perf_counter()
            encoder = Semantic(checkpoints / name, name, source)
            train_x[name], val_x[name] = encoder.embed(train), encoder.embed(validate)
            checkpoint_info[name] = source | {"backend": encoder.backend}
            timings[name] = perf_counter() - stamp
            print(name, "embedding_seconds", round(timings[name], 2), flush=True)
            del encoder
    candidates, learned = [], {}
    for arm, x in train_x.items():
        for classifier, c, balance in product(
            ("lr", "svc") if arm in vec or arm == "hybrid" else ("lr",), (0.5, 2.0), (False, True)
        ):
            key = f"{arm}/{classifier}/{c}/{int(balance)}"
            model = estimator(classifier, c, balance).fit(x, yt)
            threshold, metric = choose_threshold(
                yv, coefficients(model, val_x[arm]), 0.5 if classifier == "lr" else 0.0
            )
            entry = dict(
                id=key,
                arm=arm,
                classifier=classifier,
                c=c,
                balanced=balance,
                threshold=threshold,
                validation=metric,
            )
            learned[key] = model
            candidates.append(entry)
    selected = max(
        candidates,
        key=lambda e: (e["validation"]["macro_f1"], e["validation"]["balanced_accuracy"]),
    )
    output.mkdir(parents=True, exist_ok=True)
    package = output / "local_fit.joblib"
    joblib.dump(dict(vectorizers=vec, learned=learned), package, compress=3)
    versions = {
        name: __import__(name).__version__ for name in ("numpy", "scipy", "sklearn", "joblib")
    }
    if checkpoints:
        versions.update(
            {name: __import__(name).__version__ for name in ("onnxruntime", "tokenizers")}
        )
    study = dict(
        seed=SEED,
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        logical_cores=os.cpu_count(),
        versions=versions,
        checkpoint_info=checkpoint_info,
        training_seconds=perf_counter() - start,
        budget_seconds=budget,
        embedding_seconds=timings,
        input_manifest=digest(data / "split_manifest.json"),
        fit_artifact_sha256=digest(package),
        validation_baselines={
            "majority": score(yv, np.full(len(yv), majority)),
            "heuristic": score(yv, content(validate)),
        },
        majority=majority,
        selected=selected["id"],
        candidates=candidates,
    )
    write(output / "validation_freeze.json", study)


def paired_clusters(y, p, q, rows):
    groups = sorted({row["host"] for row in rows})
    if len(groups) < 2:
        return None
    host = np.array([r["host"] for r in rows])
    indices = [np.flatnonzero(host == value) for value in groups]
    rng = np.random.default_rng(SEED)
    diffs = []
    for picks in rng.integers(len(groups), size=(1500, len(groups))):
        subset = np.concatenate([indices[index] for index in picks])
        if len(set(y[subset])) == 2:
            diffs.append(
                score(y[subset], p[subset])["macro_f1"] - score(y[subset], q[subset])["macro_f1"]
            )
    if not diffs:
        return None
    return dict(
        host_clusters=len(groups),
        valid_replicates=len(diffs),
        ci95=[float(x) for x in np.quantile(diffs, [0.025, 0.975])],
    )


def historical_predictions(rows):
    active = current_dir()
    bodies = [row["text"] for row in rows]
    enabled = np.array([sufficient(features(text)) for text in bodies])
    results = {}
    for package in sorted(p for p in active.parent.iterdir() if (p / "model1.json").is_file()):
        version = "active" if package == active else package.name
        for arm in ("model1", "model2"):
            model = ModelAdapter(package, arm)
            probability = model.probabilities(bodies)
            binary = (probability >= model.meta["threshold"]).astype(int)
            results[f"historical/{version}/{arm}/diagnostic"] = binary
            results[f"historical/{version}/{arm}/gated"] = np.where(enabled, binary, -1)
    return results


def evaluate(data, output, checkpoints):
    manifest = load(data / "split_manifest.json")
    freeze_path = output / "validation_freeze.json"
    frozen = load(freeze_path)
    if frozen["input_manifest"] != digest(data / "split_manifest.json"):
        raise ValueError("Контрольный манифест изменился после валидации")
    local_fit = output / "local_fit.joblib"
    if digest(local_fit) != frozen["fit_artifact_sha256"]:
        raise ValueError("Несовпадение хеша локальных результатов fit")
    if (output / "heldout.json").exists():
        raise FileExistsError("Тест уже оценён этим зафиксированным пакетом")
    assert set(manifest["hosts"]["test"]).isdisjoint(
        manifest["hosts"]["train"] + manifest["hosts"]["validation"]
    )
    test = shard(data, "test", manifest)
    y = targets(test)
    # Внутренний файл создан процессом fit и сверяется по зафиксированному SHA-256.
    trained = joblib.load(local_fit)
    matrices = lexical_matrices(test, trained["vectorizers"])
    for arm, info in frozen["checkpoint_info"].items():
        if checkpoints is None:
            raise ValueError("Укажите локальные артефакты семантических моделей")
        matrices[arm] = Semantic(checkpoints / arm, arm, info).embed(test)
    predictions = {
        entry["id"]: (
            coefficients(trained["learned"][entry["id"]], matrices[entry["arm"]])
            >= entry["threshold"]
        ).astype(int)
        for entry in frozen["candidates"]
    }
    predictions.update(majority=np.full(len(y), frozen["majority"]), heuristic=content(test))
    predictions.update(historical_predictions(test))
    by_language = np.array([r["language"] for r in test])
    sections = {"all": np.ones(len(y), dtype=bool)} | {
        lang: by_language == lang for lang in sorted(set(by_language))
    }
    metrics = {
        part: {name: score(y[mask], prediction[mask]) for name, prediction in predictions.items()}
        for part, mask in sections.items()
    }
    selected = frozen["selected"]
    interval = paired_clusters(y, predictions[selected], predictions["heuristic"], test)
    observed = metrics["all"]
    delta = observed[selected]["macro_f1"] - observed["heuristic"]["macro_f1"]
    counts = {lang: dict(Counter(map(int, y[mask]))) for lang, mask in sections.items()}
    gate = dict(
        delta_macro_f1=float(delta),
        cluster_interval=interval,
        margin_at_least_point_02=delta >= 0.02,
        interval_above_zero=bool(interval and interval["ci95"][0] > 0),
        recall_not_lower=observed[selected]["recall"] >= observed["heuristic"]["recall"],
        bilingual_min_class_count=all(
            min(counts.get(lang, {}).get(k, 0) for k in (0, 1)) >= 10 for lang in ("ru", "en")
        ),
    )
    result = dict(
        validation_sha256=digest(freeze_path),
        test_sha256=manifest["files"]["test.json"],
        selected=selected,
        counts=counts,
        metrics=metrics,
        gate=gate,
    )
    write(output / "heldout.json", result)
    write(
        output / "local_predictions.json",
        {
            row["id"]: {name: int(p[i]) for name, p in predictions.items()}
            for i, row in enumerate(test)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--budget-seconds", type=int, default=BUDGET_SECONDS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.budget_seconds <= BUDGET_SECONDS:
        parser.error("Предельный бюджет составляет 14 400 секунд")
    if args.stage == "fit" and not args.worker:
        subprocess.run(
            [sys.executable, "-m", "ml.domain_trial", *sys.argv[1:], "--worker"],
            check=True,
            timeout=args.budget_seconds,
        )
        return
    with threadpool_limits(limits=3):
        if args.stage == "fit":
            fit(args.data, args.output, args.checkpoints, args.budget_seconds)
        else:
            evaluate(args.data, args.output, args.checkpoints)


if __name__ == "__main__":
    main()
