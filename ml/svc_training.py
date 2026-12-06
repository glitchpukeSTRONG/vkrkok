"""Загрузка контрольных данных и обучение LinearSVC из приложения."""

import argparse
import re
import shutil
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

from app.fetcher import FetchError, Fetcher
from app.models import LinearSVCAdapter, read_json
from app.svc_package import (
    ARCHIVE_LIMIT, json_bytes, read_archive, sha256, write_package,
)
from ml.education_experiment import score
from ml.svc_colab import reproduce
from ml.svc_release import FIT_FILES, load_control, targets

CORPUS_ORIGINS = frozenset({
    "https://raw.githubusercontent.com",
    "https://huggingface.co",
})


def prepare_data(source, expected, target, transport=None):
    target.mkdir()
    network = source.lower().startswith(("http://", "https://"))
    if network:
        if not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
            raise ValueError("Укажите SHA-256 архива из доверенного источника")
        print("Загрузка закреплённого архива…", flush=True)
        fetcher = (
            Fetcher(allowed_origins=CORPUS_ORIGINS) if transport is None
            else Fetcher(transport, allowed_origins=CORPUS_ORIGINS)
        )
        reply = fetcher.fetch(
            source, Event(), limit=ARCHIVE_LIMIT, timeout=90, https_only=True,
        )
        if reply.status != 200:
            raise ValueError(f"Архив не получен: HTTP {reply.status}")
        data = reply.body
        if sha256(data) != expected.lower():
            raise ValueError("SHA-256 загруженного архива не совпал")
    else:
        path = Path(source)
        if path.name == "split_manifest.json":
            load_control(path.parent)
            for name in FIT_FILES:
                shutil.copyfile(path.parent / name, target / name)
            return {"kind": "local_manifest"}
        if path.stat().st_size > ARCHIVE_LIMIT:
            raise ValueError("Архив данных превышает 12 МиБ")
        data = path.read_bytes()
    files = read_archive(BytesIO(data), {
        "split_manifest.json": 65536,
        "train.json": 8 * 1024 * 1024,
        "validation.json": 4 * 1024 * 1024,
    })
    for name, content in files.items():
        (target / name).write_bytes(content)
    if network:
        final = urlsplit(reply.url)
        return {
            "kind": "approved_https",
            "origin": f"{final.scheme}://{final.netloc}",
            "archive_sha256": sha256(data),
        }
    return {"kind": "local_archive", "archive_sha256": sha256(data)}


def validate_candidate(candidate, reference, validation):
    y = targets(validation)
    actual = score(
        y, (candidate.margins(validation) >= candidate.threshold).astype(int),
    )
    baseline = score(
        y, (reference.margins(validation) >= reference.threshold).astype(int),
    )
    return {
        "validation": actual,
        "release_validation": baseline,
        "verified": all(
            actual[key] >= baseline[key] for key in ("accuracy", "macro_f1")
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--sha256", default="")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1] / "models" / "linear-svc"
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
            inputs = Path(work) / "input"
            result = Path(work) / "model"
            source = prepare_data(args.source, args.sha256, inputs)
            _, train, validation = load_control(inputs)
            train_hosts = {item["host"] for item in train}
            valid_hosts = {item["host"] for item in validation}
            if train_hosts & valid_hosts:
                raise ValueError("Домены обучения и валидации пересекаются")
            provenance = {
                "source": source,
                "input_sha256": {
                    name: sha256((inputs / name).read_bytes())
                    for name in sorted(FIT_FILES)
                },
                "train_rows": len(train), "validation_rows": len(validation),
            }
            if args.candidate:
                print("Проверка кандидата на отдельной валидации…", flush=True)
                assessment = validate_candidate(
                    LinearSVCAdapter(args.candidate),
                    LinearSVCAdapter(package), validation,
                )
                assessment["provenance"] = provenance
                args.output.write_bytes(json_bytes(assessment))
            else:
                print("Обучение LinearSVC на CPU и валидация…", flush=True)
                reproduce(inputs, package, result, 14400)
                report = read_json(result / "reproduction.json")
                write_package(args.output, result, {
                    "validation": report["metrics_validation"],
                    "training_and_validation_seconds":
                        report["training_and_validation_seconds"],
                    "provenance": provenance | {"seed": report["seed"]},
                })
                print("Кандидат прошёл контроль и сохранён", flush=True)
    except (FetchError, OSError, ValueError, KeyError) as exc:
        print(f"Ошибка LinearSVC — {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
