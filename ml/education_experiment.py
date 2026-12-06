"""Сравнивает образовательную классификацию на зафиксированной внешней выборке."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from app.features import NAMES, features, normalize, sufficient
from app.models import ModelAdapter, current_dir
from ml.train import fit_pair, policy

SEED = 42
HEADING = re.compile(
    r"\b(?:lecture notes|lecture\s*\d|tutorial|exercises?|problem set|worked example|"
    r"study guide|учебное пособие|конспект|лекци\w*|упражнен\w*|практикум)\b",
    re.I,
)
MARKERS = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        r"\b(?:for example|in the following example|например|рассмотрим пример)\b",
        r"\b(?:defined as|called a|refers to|означает|называется|определяется как)\b",
        r"\b(?:therefore|because|следовательно|поскольку|таким образом)\b",
        r"\b(?:exercise|prove that|implement a|постройте|вычислите|докажите|упражнение)\b",
        r"\b(?:consider the|suppose that|let us |рассмотрим|предположим|обозначим)\b",
    )
)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(y, prediction):
    mask = prediction >= 0
    y, p = y[mask], prediction[mask]
    if not len(y):
        return dict(n=0, accuracy=None, balanced_accuracy=None, macro_f1=None, recall=None)
    tn, fp, fn, tp = np.bincount(y * 2 + p, minlength=4).tolist()
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    f0 = 2 * tn / (2 * tn + fn + fp) if 2 * tn + fn + fp else 0
    f1 = 2 * tp / (2 * tp + fn + fp) if 2 * tp + fn + fp else 0
    return dict(
        n=len(y),
        accuracy=(tp + tn) / len(y),
        balanced_accuracy=(recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
        macro_f1=(f0 + f1) / 2 if len(set(y)) == 2 else None,
        recall=recall,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def matrix(cards):
    return pd.DataFrame([dict(row, **dict(zip(NAMES, features(row["text"])))) for row in cards])


def english_models(rows, test):
    frame = matrix(rows)
    train = frame[frame.section == "train"]
    valid = frame[frame.section == "validation"]
    assert set(train.host).isdisjoint(valid.host)
    assert train.label.nunique() == valid.label.nunique() == 2
    assert set(frame.host).isdisjoint(test.host)
    with threadpool_limits(limits=3):
        result, fitted, times = fit_pair(
            train, {"validation": valid, "external": test}, ablate=True
        )
        char = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=20000,
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32,
        )
        lx = char.fit_transform(train.text)
        lr = LogisticRegression(C=2, max_iter=500, random_state=SEED).fit(lx, train.label)
        result["char_lr"] = {
            key: lr.predict_proba(char.transform(part.text))[:, 1]
            for key, part in (("validation", valid), ("external", test))
        }
    reference = np.full(len(test), train.label.mode()[0], dtype=int)
    out = {"majority": score(test.label.to_numpy(), reference)}
    values = {}
    for arm, p in result.items():
        t, margin = policy(valid.label, p["validation"])
        binary = (p["external"] >= t).astype(int)
        out[arm] = dict(
            threshold=t,
            margin=margin,
            validation=score(valid.label.to_numpy(), (p["validation"] >= t).astype(int)),
            external=score(test.label.to_numpy(), binary),
            decisive=score(
                test.label.to_numpy(), np.where(abs(p["external"] - t) <= margin, -1, binary)
            ),
        )
        values[arm] = p["external"]
    return dict(
        train=dict(n=len(train), positive=int(train.label.sum()), hosts=train.host.nunique()),
        validation=dict(n=len(valid), positive=int(valid.label.sum()), hosts=valid.host.nunique()),
        models=out,
        fit_seconds=list(times),
        word_vocab_size=len(fitted[0].vocabulary_),
        char_vocab_size=len(char.vocabulary_),
    ), values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = args.data
    frozen = load(data / "frozen.json")
    assert all(digest(data / name) == checksum for name, checksum in frozen.items())
    manual = load(data / "education_labels.json")
    binary = {r["id"]: r for r in manual if r["label"] in (0, 1)}
    cards = [
        dict(
            r,
            label=binary[r["id"]]["label"],
            text=normalize(r["text"]),
            lang=binary[r["id"]]["language"],
            host=host_group(r["final"]),
        )
        for r in load(data / "blind_cards.json")
        if r["id"] in binary
    ]
    card_ids = {row["id"] for row in cards}
    assert card_ids == set(binary) and len(card_ids) == len(cards)
    frame = matrix(cards)
    truth = frame.label.to_numpy()
    features_only = frame[list(NAMES)].to_numpy()
    enabled = np.array([sufficient(row) for row in features_only])
    corpus = load(data / "russian_source.json")
    package = current_dir()
    train = next(r for r in corpus if r["split"] == "train" and r["package"] == package.name)
    majority = max(train["classes"], key=train["classes"].get)
    predictions = {
        "majority": np.full(len(frame), int(majority)),
        "headings": np.array(
            [int(bool(HEADING.search(row["title"] + " " + row["headings"]))) for row in cards]
        ),
        "content": np.array(
            [int(sum(bool(rule.search(t)) for rule in MARKERS) >= 2) for t in frame.text]
        ),
    }
    probabilities, hit_rates = {}, {}
    thresholds = {}
    for name in ("model1", "model2"):
        model = ModelAdapter(package, name)
        probabilities[name] = p = model.probabilities(frame.text.tolist())
        threshold, margin = model.meta["threshold"], model.meta["margin"]
        thresholds[name] = {"threshold": threshold, "margin": margin}
        predicted = (p >= threshold).astype(int)
        predictions[name + "_diagnostic"] = predicted
        predictions[name + "_enabled"] = np.where(enabled, predicted, -1)
        predictions[name + "_decisive"] = np.where(
            enabled & (abs(p - threshold) > margin), predicted, -1
        )
        tokenize = model.vec.build_tokenizer()
        words = [tokenize(text.lower()) for text in frame.text]
        vocab = model.meta["vocabulary"]
        hit_rates[name] = np.array(
            [sum(word in vocab for word in doc) / max(1, len(doc)) for doc in words]
        )
    lang = frame.lang.to_numpy()
    strata = {"all": np.ones(len(frame), dtype=bool), "direct": frame.origin == "direct"}
    strata.update({value: lang == value for value in sorted(set(lang))})
    results = {}
    for group, mask in strata.items():
        results[group] = dict(
            size=int(np.sum(mask)),
            counts=dict(Counter(map(int, truth[mask]))),
            cyrillic_median=float(np.median(frame.cyrillic_share.to_numpy()[mask])),
            vocabulary_hit_median={
                name: float(np.median(v[mask])) for name, v in hit_rates.items()
            },
            probability_median={
                name: float(np.median(v[mask])) for name, v in probabilities.items()
            },
            scores={name: score(truth[mask], p[mask]) for name, p in predictions.items()},
        )
    cohort = frame[frame.lang == "en"]
    english, en_values = english_models(load(data / "fineweb_clean.json"), cohort)
    per_page = []
    for i, row in enumerate(cards):
        per_page.append(
            dict(
                id=row["id"],
                label=row["label"],
                lang=row["lang"],
                contact=row["university"],
                cyrillic_share=float(frame.iloc[i].cyrillic_share),
                p={name: float(p[i]) for name, p in probabilities.items()},
                pred={name: int(p[i]) for name, p in predictions.items()},
            )
        )
    for i, (_, row) in enumerate(cohort.iterrows()):
        per_page_item = next(item for item in per_page if item["id"] == row.id)
        per_page_item["english_experiment"] = {name: float(p[i]) for name, p in en_values.items()}
    report = dict(
        package=package.name,
        thresholds=thresholds,
        seed=SEED,
        frozen=frozen,
        russian_training_majority=int(majority),
        cohorts=results,
        english_experiment=english,
    )
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (data / "per_page_predictions.json").write_text(
        json.dumps(per_page, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def host_group(url):
    name = (urlsplit(url).hostname or "").casefold().removeprefix("www.")
    parts = name.split(".")
    suffixes = {
        "co.uk",
        "ac.uk",
        "gov.uk",
        "org.uk",
        "com.au",
        "edu.au",
        "co.in",
        "com.br",
        "co.nz",
    }
    length = 3 if ".".join(parts[-2:]) in suffixes else 2
    return ".".join(parts[-length:])


if __name__ == "__main__":
    main()
