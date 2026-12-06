"""Обучение и оценка классификаторов образовательного текста.

ФИО — Кустарев Георгий Андреевич.
Тема ВКР — «Интеллектуальный анализ и классификация веб-сайтов».
"""

import argparse
import importlib.metadata
import os
import platform
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
from catboost import CatBoostClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from app.features import NAMES
from app.models import AUTHOR_NAME, THESIS_TITLE, ModelAdapter, read_json, vectorizer
from ml.data import prepare
from ml.source import REPO, REV, SEED, digest, download, json_file

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SVD_DIM = 40
CAT_PARAMS = dict(
    iterations=220,
    depth=6,
    learning_rate=0.1,
    loss_function="Logloss",
    thread_count=3,
    random_seed=SEED,
    verbose=False,
    allow_writing_files=False,
)


def fit_pair(train, evaluate, ablate=False, cat_options=None, lr_c=2):
    """Каждый вызов заново обучает словарь, IDF, SVD и классификаторы на train."""
    cat_options = CAT_PARAMS if cat_options is None else cat_options
    start = perf_counter()
    vec = vectorizer()
    x = vec.fit_transform(train.text)
    shared_time = perf_counter() - start
    lr = LogisticRegression(C=lr_c, max_iter=500, random_state=SEED).fit(x, train.label)
    lr_time = perf_counter() - start
    transformed = {s: vec.transform(df.text) for s, df in evaluate.items()}
    probabilities = {
        "model1": {s: lr.predict_proba(z)[:, 1] for s, z in transformed.items()}
    }
    start = perf_counter()
    svd = TruncatedSVD(n_components=min(SVD_DIM, x.shape[1] - 1), random_state=SEED)
    z = svd.fit_transform(x)
    numerics = train[list(NAMES)].to_numpy(np.float32)
    cat = CatBoostClassifier(**cat_options).fit(
        np.column_stack((z, numerics)), train.label
    )
    cat_time = shared_time + perf_counter() - start
    projected = {s: svd.transform(v) for s, v in transformed.items()}
    probabilities["model2"] = {
        s: cat.predict_proba(
            np.column_stack((v, evaluate[s][list(NAMES)].to_numpy(np.float32))),
            thread_count=3,
        )[:, 1]
        for s, v in projected.items()
    }
    if ablate:
        reduced = CatBoostClassifier(**cat_options).fit(z, train.label)
        probabilities["svd_only"] = {
            s: reduced.predict_proba(v, thread_count=3)[:, 1]
            for s, v in projected.items()
        }
    return probabilities, (vec, lr, svd, cat), (lr_time, cat_time)


def summary(y, p, threshold):
    classes = p >= threshold
    return dict(
        accuracy=float(accuracy_score(y, classes)),
        macro_f1=f1_score(y, classes, average="macro"),
        per_class=classification_report(
            y, classes, labels=[0, 1], output_dict=True, zero_division=0
        ),
        confusion=confusion_matrix(y, classes, labels=[0, 1]).tolist(),
    )


def policy(y, p):
    # Равенство F1 разрешаем в пользу порога, ближайшего к 0.5.
    grid = np.arange(15, 86) / 100
    threshold = max(
        grid, key=lambda t: (f1_score(y, p >= t, average="macro"), -abs(t - 0.5))
    )
    # Направить на ручную проверку около 15% самых пограничных примеров validation.
    return float(threshold), float(np.quantile(np.abs(p - threshold), 0.15))


def save_model(stage, name, fitted, version, threshold, margin):
    vec, lr, svd, cat = fitted
    npz = stage / f"{name}.npz"
    weights = lr.coef_[0] if name == "model1" else svd.components_
    np.savez_compressed(npz, weights=weights, idf=vec.idf_)
    hashes = {npz.name: digest(npz)}
    if name == "model2":
        cat.save_model(str(stage / "model2.cbm"))
        hashes["model2.cbm"] = digest(stage / "model2.cbm")
    json_file(
        stage / f"{name}.json",
        dict(
            author=AUTHOR_NAME,
            thesis_title=THESIS_TITLE,
            version=version,
            threshold=threshold,
            margin=margin,
            files=hashes,
            intercept=float(lr.intercept_[0]) if name == "model1" else None,
            vocabulary={word: int(idx) for word, idx in vec.vocabulary_.items()},
        ),
    )


def figures(metrics, eda, dest):
    dest.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, (name, model) in zip(axes, metrics["models"].items()):
        cm = np.array(model["test"]["confusion"])
        ax.imshow(cm, cmap="Blues")
        for (i, j), n in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                color="white" if n > cm.max() / 2 else "black",
            )
        ax.set(
            title=name,
            xlabel="Решение модели",
            ylabel="Метка корпуса",
            xticks=[0, 1],
            yticks=[0, 1],
        )
    fig.savefig(dest / "confusion.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    pairs = sorted(eda["train_pearson"].items(), key=lambda pair: pair[1])
    ax.barh([k for k, _ in pairs], [v for _, v in pairs])
    ax.set_xlabel("Корреляция с классом корпуса, train")
    fig.savefig(dest / "features.png", dpi=150)
    plt.close(fig)


def run(
    repo=REPO, revision=REV, root=Path("."), cat_device="CPU", protocol="regularized"
):
    cat_options = CAT_PARAMS
    regularized = protocol == "regularized"
    lr_c = 1 if regularized else 2
    if regularized:
        cat_options = cat_options | {"depth": 3, "l2_leaf_reg": 10}
    if cat_device == "GPU":
        cat_options = cat_options | {"task_type": "GPU", "devices": "0"}
    raw = download(repo, revision, root / "data", reserved_test=regularized)
    models, reports = root / "models", root / "reports"
    for folder in (models, reports):
        folder.mkdir(exist_ok=True)
    version = uuid.uuid4().hex
    # Рабочий каталог изолирует расчёты до замены активного пакета.
    prep = root / "data" / "prepared" / version
    print("Очистка и анализ пересечений", flush=True)
    frames = prepare(raw, prep)
    train = frames["train"]
    manifest = read_json(raw / "source.json")
    eda = read_json(prep / "eda.json")
    metrics = dict(
        version=version,
        python=sys.version,
        platform=platform.platform(),
        device="CPU" if cat_device == "CPU" else "CPU + GPU CatBoost",
        protocol=protocol,
        dataset=manifest,
        eda=eda,
        seed=SEED,
        models={},
        versions={
            p: importlib.metadata.version(p)
            for p in ("scikit-learn", "CatBoost", "numpy", "pyarrow", "pandas", "scipy")
        },
        parameters=dict(
            tfidf={
                "max_features": 10000,
                "ngram_range": [1, 2],
                "min_df": 2,
                "sublinear_tf": True,
            },
            lr_C=lr_c,
            svd_dim=SVD_DIM,
            cat=cat_options,
        ),
    )
    folds = {key: [] for key in ("model1", "model2", "svd_only")}
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    with (
        tempfile.TemporaryDirectory(dir=models, prefix=".stage-") as tmp,
        threadpool_limits(limits=3),
    ):
        stage = Path(tmp) / version
        stage.mkdir()
        for i, (a, b) in enumerate(cv.split(train, train.label), 1):
            print(f"Кросс-валидация {i}/3", flush=True)
            valid = train.iloc[b]
            preds, _, _times = fit_pair(
                train.iloc[a],
                {"fold": valid},
                ablate=True,
                cat_options=cat_options,
                lr_c=lr_c,
            )
            for name, result in preds.items():
                folds[name].append(
                    summary(valid.label, result["fold"], 0.5)["macro_f1"]
                )
        metrics["cv"] = {
            name: {"folds": vals, "mean": np.mean(vals), "std": np.std(vals)}
            for name, vals in folds.items()
        }
        print("Обучение на полном train и выбор порогов", flush=True)
        preds, fitted, times = fit_pair(
            train,
            {"validation": frames["validation"]},
            cat_options=cat_options,
            lr_c=lr_c,
        )
        # Метрики test считаем после фиксации обеих моделей и их порогов.
        for name in ("model1", "model2"):
            threshold, margin = policy(
                frames["validation"].label, preds[name]["validation"]
            )
            save_model(stage, name, fitted, version, threshold, margin)
        for i, name in enumerate(("model1", "model2")):
            adapter = ModelAdapter(stage, name)
            m = dict(
                threshold=adapter.meta["threshold"],
                margin=adapter.meta["margin"],
                fit_seconds=times[i],
            )
            for s, df in frames.items():
                start = perf_counter()
                p = adapter.probabilities(df.text.tolist())
                seconds = perf_counter() - start
                if s == "validation":
                    np.testing.assert_allclose(p, preds[name][s], atol=2e-6)
                m[s] = summary(df.label, p, m["threshold"])
                m[s].update(
                    inference_seconds=seconds,
                    review_share=float(np.mean(abs(p - m["threshold"]) <= m["margin"])),
                )
                if s == "test":
                    mistakes = np.flatnonzero(
                        (p >= m["threshold"]) != df.label.to_numpy()
                    )
                    m["errors"] = [
                        dict(
                            sha256=df.iloc[j].sha256,
                            score=int(df.iloc[j].score),
                            p=float(p[j]),
                        )
                        for j in mistakes[:10]
                    ]
            metrics["models"][name] = m
        metrics["preferred"] = max(
            metrics["models"],
            key=lambda n: metrics["models"][n]["validation"]["macro_f1"],
        )
        json_file(stage / "metrics.json", metrics)
        figures(metrics, eda, stage / "figures")
        shutil.copyfile(raw / "source.json", stage / "manifest.json")
        stage.rename(models / version)
        # Клиент считывает метрики из того же каталога, что и веса.
        folder = models / version
        (reports / "figures").mkdir(exist_ok=True)
        shutil.copytree(folder / "figures", reports / "figures" / version)
        # Один атомарный переход публикует весь комплект, в том числе при двух запусках.
        pointer = reports / f".{version}.tmp"
        shutil.copyfile(folder / "metrics.json", pointer)
        os.replace(pointer, reports / "metrics.json")
    print(f"Готово. Версия {version}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Сравнить две модели EduAudit")
    parser.add_argument("--dataset", default=REPO)
    parser.add_argument("--revision", default=REV)
    parser.add_argument("--cat-device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument(
        "--protocol", choices=("baseline", "regularized"), default="regularized"
    )
    args = parser.parse_args()
    run(args.dataset, args.revision, cat_device=args.cat_device, protocol=args.protocol)


if __name__ == "__main__":
    main()
