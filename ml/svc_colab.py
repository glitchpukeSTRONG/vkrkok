"""Контрольное переобучение LinearSVC с релизным словарём признаков."""

import argparse
import hashlib
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from app.models import LinearSVCAdapter, svc_vectorizer
from ml import svc_release as release


def compare_payloads(published, rebuilt):
    with ZipFile(published) as reference, ZipFile(rebuilt) as candidate:
        members = ("idf.npy", "weights.npy")
        for archive in (reference, candidate):
            if sorted(archive.namelist()) != list(members):
                raise ValueError("Состав массива LinearSVC не соответствует релизу")
        return {
            name: {
                "published_sha256": hashlib.sha256(reference.read(name)).hexdigest(),
                "rebuilt_sha256": hashlib.sha256(candidate.read(name)).hexdigest(),
            }
            for name in members
        }


def reproduce(root, package, output, budget):
    if output.resolve() == package.resolve():
        raise ValueError("Укажите отдельный каталог для артефактов воспроизведения")
    _, train, validation = release.load_control(root)
    reference = LinearSVCAdapter(package)
    vocabulary = reference.meta["vocabulary"]
    start = perf_counter()
    with threadpool_limits(limits=3):
        vectorizer = svc_vectorizer(vocabulary)
        matrix = vectorizer.fit_transform(release.texts(train))
        model = release.estimator("svc", 0.5, False).fit(matrix, release.targets(train))
        margins = model.decision_function(vectorizer.transform(release.texts(validation)))
        threshold, metrics = release.choose_threshold(release.targets(validation), margins, 0.0)
    elapsed = perf_counter() - start

    weights = model.coef_.ravel()
    intercept = float(model.intercept_[0])
    matches = {
        "idf": bool(np.array_equal(vectorizer.idf_, reference.vec.idf_)),
        "weights": bool(np.array_equal(weights, reference.weights)),
        "intercept": intercept == reference.intercept,
        "threshold": threshold == reference.threshold,
        "validation_margins": bool(np.array_equal(margins, reference.margins(validation))),
    }
    if not all(matches.values()) or metrics["macro_f1"] != 1.0 or elapsed >= budget:
        raise ValueError(f"Контроль с релизным словарём не пройден: {matches}, {metrics}")

    output.mkdir(parents=True, exist_ok=True)
    payload = output / "svc.npz"
    np.savez_compressed(payload, idf=vectorizer.idf_, weights=weights)
    release.write(output / "svc.json", dict(
        reference.meta, intercept=intercept, threshold=threshold, payload_sha256=release.digest(payload),
    ))
    files = ("svc.json", "svc.npz")
    release.write(output / "reproduction.json", {
        "method": "fixed_release_vocabulary",
        "control_commit": release.CONTROL,
        "seed": release.SEED,
        "input_sha256": {name: release.digest(root / name) for name in sorted(release.FIT_FILES)},
        "train_rows": len(train),
        "validation_rows": len(validation),
        "vocabulary_size": len(vocabulary),
        "runtime": {
            "colab": "COLAB_RELEASE_TAG" in os.environ,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "nvidia_inventory": release.gpu_inventory(),
            "backend": "CPU",
            "gpu_used_by_algorithm": False,
            "versions": {
                name: version(name) for name in ("scikit-learn", "scipy", "numpy", "threadpoolctl")
            },
        },
        "training_and_validation_seconds": elapsed,
        "budget_seconds": budget,
        "threshold_raw_margin": threshold,
        "metrics_validation": metrics,
        "identical_numeric_results": matches,
        "published_artifacts_sha256": {name: release.digest(package / name) for name in files},
        "artifacts_sha256": {name: release.digest(output / name) for name in files},
        "npy_members": compare_payloads(package / "svc.npz", payload),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, default=release.BUDGET_SECONDS)
    args = parser.parse_args()
    if not 1 <= args.budget_seconds <= release.BUDGET_SECONDS:
        parser.error("Предельный бюджет составляет 14 400 секунд")
    package = Path(__file__).resolve().parents[1] / "models" / "linear-svc"
    reproduce(args.data, package, args.output, args.budget_seconds)


if __name__ == "__main__":
    main()
