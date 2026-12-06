"""Воспроизведение кандидата LinearSVC для EduAudit.

ФИО — Кустарев Георгий Андреевич.
Тема ВКР — «Интеллектуальный анализ и классификация веб-сайтов».
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from app.models import AUTHOR_NAME, THESIS_TITLE
from ml.domain_trial import (
    BUDGET_SECONDS,
    SEED,
    choose_threshold,
    create_transforms,
    estimator,
    load,
    shard,
    targets,
    texts,
    write,
)
from ml.education_experiment import digest

CONTROL = "6ef2d88c49c088ab658a88e6c89e50564e836313"
CONTROL_SPLIT = "d34370a41730e8120353315fe4da7239e96d3738449de63c661ad72bb3c6e6a5"
CONTROL_THRESHOLD = 0.0306613
FIT_FILES = {"split_manifest.json", "train.json", "validation.json"}


def load_control(root):
    if {path.name for path in root.iterdir()} != FIT_FILES:
        raise ValueError("Каталог подбора должен содержать только train, validation и манифест")
    path = root / "split_manifest.json"
    if digest(path) != CONTROL_SPLIT:
        raise ValueError("Изменился манифест контрольного корпуса")
    manifest = load(path)
    return manifest, shard(root, "train", manifest), shard(root, "validation", manifest)


def gpu_inventory():
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    result = subprocess.run(
        [executable, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=10, check=False,
    )
    return result.stdout.strip().splitlines() if result.returncode == 0 else []


def reproduce(root, output, budget):
    manifest, train, validation = load_control(root)
    cards = gpu_inventory()
    start = perf_counter()
    with threadpool_limits(limits=3):
        vec = create_transforms()["char"]
        x_train = vec.fit_transform(texts(train))
        svc = estimator("svc", 0.5, False).fit(x_train, targets(train))
        values = svc.decision_function(vec.transform(texts(validation)))
        cut, metrics = choose_threshold(targets(validation), values, 0.0)
    elapsed = perf_counter() - start
    if (abs(cut - CONTROL_THRESHOLD) > 5e-6 or metrics["macro_f1"] != 1.0
            or elapsed >= budget):
        raise ValueError("Контрольный результат LinearSVC не воспроизведён")
    output.mkdir(parents=True, exist_ok=True)
    payload = output / "svc.npz"
    info = output / "svc.json"
    np.savez_compressed(payload, idf=vec.idf_, weights=svc.coef_.ravel())
    write(info, {
        "format": 1,
        "algorithm": "TF-IDF char_wb (3,5) + LinearSVC",
        "control_commit": CONTROL,
        "author": AUTHOR_NAME,
        "thesis": THESIS_TITLE,
        "version": f"{CONTROL[:7]}-linear-svc",
        "score_type": "decision_function",
        "intercept": float(svc.intercept_[0]),
        "threshold": cut,
        "vocabulary": {key: int(value) for key, value in sorted(vec.vocabulary_.items())},
        "payload_sha256": digest(payload),
    })
    write(output / "reproduction.json", {
        "control_commit": CONTROL,
        "seed": SEED,
        "input_manifest_sha256": CONTROL_SPLIT,
        "input_sha256": manifest["files"],
        "files_used": sorted(FIT_FILES),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "vectorizer": {
            "input": "title newline headings newline normalized visible text",
            "analyzer": "char_wb", "ngram_range": [3, 5], "lowercase": True, "min_df": 2,
            "max_features": 32000, "sublinear_tf": True, "smooth_idf": True,
            "norm": "l2", "dtype": "float32",
        },
        "linear_svc": {
            "C": 0.5, "class_weight": None, "loss": "squared_hinge", "penalty": "l2",
            "dual": "auto", "max_iter": 1600,
        },
        "runtime": {
            "colab": "COLAB_RELEASE_TAG" in os.environ,
            "python": platform.python_version(), "platform": platform.platform(),
            "cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
            "nvidia_inventory": cards, "backend": "CPU", "gpu_used_by_algorithm": False,
            "declared_threads": 3,
            "versions": {
                name: version(name) for name in ("scikit-learn", "scipy", "numpy", "threadpoolctl")
            },
        },
        "training_and_validation_seconds": elapsed,
        "budget_seconds": budget,
        "threshold_raw_margin": cut,
        "metrics_validation": metrics,
        "artifacts_sha256": {path.name: digest(path) for path in (payload, info)},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, default=BUDGET_SECONDS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.budget_seconds <= BUDGET_SECONDS:
        parser.error("Предельный бюджет составляет 14 400 секунд")
    if args.worker:
        reproduce(args.data, args.output, args.budget_seconds)
    else:
        subprocess.run(
            [sys.executable, "-m", "ml.svc_release", *sys.argv[1:], "--worker"],
            check=True, timeout=args.budget_seconds,
        )


if __name__ == "__main__":
    main()
