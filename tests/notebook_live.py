"""Исполняет тетрадь отдельным локальным ядром Jupyter и проверяет выгрузку."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from zipfile import ZipFile

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def verify_export(workdir, expected):
    metrics_path = workdir / "reports" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["dataset"] == expected["dataset"]
    assert metrics["eda"] == expected["eda"]
    assert metrics["cv"] == expected["cv"]
    version = metrics["version"]
    with ZipFile(workdir / "eduaudit-models.zip") as archive:
        assert archive.testzip() is None
        assert archive.read("reports/metrics.json") == metrics_path.read_bytes()
        assert archive.read(f"models/{version}/manifest.json")
        for name, result in metrics["models"].items():
            original = expected["models"][name]
            assert result["errors"] == original["errors"]
            for split in ("train", "validation", "test"):
                portable = result[split].copy()
                frozen = original[split].copy()
                portable.pop("inference_seconds")
                frozen.pop("inference_seconds")
                assert portable == frozen
            meta = json.loads(archive.read(f"models/{version}/{name}.json"))
            reference = ROOT / "models" / expected["version"] / f"{name}.json"
            saved_meta = json.loads(reference.read_text(encoding="utf-8"))
            assert meta["author"] == saved_meta["author"]
            assert meta["thesis_title"] == saved_meta["thesis_title"]
            for filename, digest in meta["files"].items():
                payload = archive.read(f"models/{version}/{filename}")
                assert hashlib.sha256(payload).hexdigest() == digest
        for graph in ("confusion.png", "features.png"):
            assert archive.read(f"reports/figures/{version}/{graph}").startswith(
                b"\x89PNG"
            )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True)
    for key, directory in (
        ("IPYTHONDIR", "ipython"),
        ("JUPYTER_CONFIG_DIR", "jupyter-config"),
        ("JUPYTER_DATA_DIR", "jupyter-data"),
        ("JUPYTER_RUNTIME_DIR", "jupyter-runtime"),
    ):
        os.environ.setdefault(key, str(workdir / directory))
    if args.cache:
        shutil.copytree(args.cache, workdir / "data" / "raw" / args.cache.name)
    source = ROOT / "notebooks" / "train.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)

    def show_progress(cell, cell_index):
        if cell.cell_type == "code":
            print(f"Исполняется ячейка {cell_index + 1}", flush=True)

    client = NotebookClient(
        notebook,
        kernel_name="python3",
        startup_timeout=45,
        timeout=1800,
        resources={"metadata": {"path": str(workdir)}},
        on_cell_start=show_progress,
    )
    client.execute()
    nbformat.write(notebook, workdir / "train.executed.ipynb")
    expected = json.loads(
        (ROOT / "reports" / "metrics.json").read_text(encoding="utf-8")
    )
    metrics = verify_export(workdir, expected)
    result = {
        "runtime": "Локальный Jupyter, CPU",
        "code_cells": sum(cell.cell_type == "code" for cell in notebook.cells),
        "cache_used": bool(args.cache),
        "release_version": expected["version"],
        "run_version": metrics["version"],
        "dataset_revision": metrics["dataset"]["revision"],
        "verified": [
            "eda", "cv", "split_metrics", "package_hashes", "model_attribution", "graphs"
        ],
    }
    if args.report:
        args.report.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
