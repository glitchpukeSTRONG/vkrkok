"""Проверка регуляризации на train и validation без чтения test."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from app.features import NAMES
from app.models import ModelAdapter, current_dir, read_json, vectorizer
from ml.source import SEED, json_file
from ml.train import CAT_PARAMS, SVD_DIM, policy, summary


def run_validation(data, output):
    train = pd.read_parquet(data / "train.parquet")
    valid = pd.read_parquet(data / "validation.parquet")
    results = []

    def measure(name, model, x, v, parameters):
        p = model.predict_proba(v)[:, 1]
        threshold, _ = policy(valid.label, p)
        results.append(
            dict(
                name=name,
                parameters=parameters,
                threshold=threshold,
                train_f1=f1_score(
                    train.label,
                    model.predict_proba(x)[:, 1] >= threshold,
                    average="macro",
                ),
                validation_f1=f1_score(valid.label, p >= threshold, average="macro"),
            )
        )

    with threadpool_limits(limits=3):
        vec = vectorizer()
        x, v = vec.fit_transform(train.text), vec.transform(valid.text)
        for c in (2, 1, 0.5, 0.25):
            lr = LogisticRegression(C=c, max_iter=500, random_state=SEED)
            measure("model1", lr.fit(x, train.label), x, v, {"C": c})
        svd = TruncatedSVD(n_components=SVD_DIM, random_state=SEED)
        z = np.column_stack(
            (svd.fit_transform(x), train[list(NAMES)].to_numpy(np.float32))
        )
        w = np.column_stack((svd.transform(v), valid[list(NAMES)].to_numpy(np.float32)))
        for depth, iterations, l2 in (
            (6, 220, 3),
            (5, 220, 8),
            (4, 160, 10),
            (3, 220, 10),
        ):
            options = dict(depth=depth, iterations=iterations, l2_leaf_reg=l2)
            cat = CatBoostClassifier(**(CAT_PARAMS | options))
            measure("model2", cat.fit(z, train.label), z, w, options)

    json_file(
        output,
        dict(
            train_rows=len(train), validation_rows=len(valid), seed=SEED, models=results
        ),
    )
    return results


def compare_frozen(data, active, baseline, output):
    """Применяет зафиксированные пороги двух версий к одному резервному test."""
    manifest = read_json(active / "manifest.json")
    reference = read_json(baseline / "manifest.json")
    if (
        not manifest.get("reserved_test")
        or manifest["revision"] != reference["revision"]
    ):
        raise ValueError("Для сравнения нужен резервный test той же ревизии")
    first, second = (
        {i for start, n in m["ranges"]["test"] for i in range(start, start + n)}
        for m in (manifest, reference)
    )
    if first & second:
        raise ValueError("Обнаружено пересечение разделов test")
    test = pd.read_parquet(data / "test.parquet")
    if not set(test.source_row) <= first:
        raise ValueError("Подготовленные строки не совпадают с резервным test")
    out = {}
    for package in (baseline, active):
        scores = {}
        for name in ("model1", "model2"):
            model = ModelAdapter(package, name)
            p = model.probabilities(test.text)
            scores[name] = summary(test.label, p, model.meta["threshold"])
        out[package.name] = scores
    json_file(
        output,
        dict(revision=manifest["revision"], reserved_test_rows=len(test), versions=out),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-baseline", type=Path)
    args = parser.parse_args()
    current = current_dir()
    data = args.data_dir or Path("data/prepared") / current.name
    if args.compare_baseline:
        output = args.output or Path("reports/regularization_holdout.json")
        compare_frozen(data, current, args.compare_baseline, output)
    else:
        run_validation(
            data, args.output or Path("reports/regularization_validation.json")
        )
