"""Проверка и перенос пакетов основной модели."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from app.models import LinearSVCAdapter

ARCHIVE_LIMIT = 12 * 1024 * 1024
MODEL_FILES = ("model3.json", "model3.npz", "metrics.json")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n").encode("utf-8")


def read_archive(source, limits):
    """Читаем только ожидаемые элементы, без распаковки путей из ZIP."""
    try:
        with ZipFile(source) as archive:
            items = archive.infolist()
            correct_names = set(archive.namelist()) == limits.keys()
            if len(items) != len(limits) or not correct_names:
                raise ValueError("Недопустимый состав ZIP")
            if any(item.file_size > limits[item.filename] for item in items):
                raise ValueError("Превышен размер элемента ZIP")
            return {item.filename: archive.read(item) for item in items}
    except (BadZipFile, NotImplementedError, RuntimeError) as exc:
        raise ValueError(f"Не удалось прочитать ZIP — {exc}") from exc


def write_package(destination, package, metrics):
    if not list(metrics_rows(metrics)):
        raise ValueError("Для сохранения пакета требуются метрики LinearSVC")
    model = LinearSVCAdapter(package)
    contents = {
        "model3.json": (package / "svc.json").read_bytes(),
        "model3.npz": (package / "svc.npz").read_bytes(),
        "metrics.json": json_bytes(metrics),
    }
    contents["manifest.json"] = json_bytes({
        "format": 1,
        "model": model.name,
        "files": {name: sha256(data) for name, data in contents.items()},
    })
    # Готовый ZIP заменяет файл назначения только после полного сохранения.
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        archive = Path(stage) / "model3.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as handle:
            for name, content in contents.items():
                handle.writestr(name, content)
        archive.replace(destination)


def metrics_rows(metrics):
    for split in ("validation", "test"):
        if split in metrics:
            row = metrics[split]
            keys = ("accuracy", "macro_f1", "balanced_accuracy", "recall")
            if (type(row["n"]) is not int or row["n"] < 1
                    or any(type(row[key]) not in (int, float)
                           or not 0 <= row[key] <= 1 for key in keys)):
                raise ValueError("Некорректные метрики LinearSVC")
            yield split, row


def import_package(source, destination):
    if source.stat().st_size > ARCHIVE_LIMIT:
        raise ValueError("Пакет LinearSVC превышает 12 МиБ")
    files = read_archive(source, {
        "manifest.json": 8192, "model3.json": 4 * 1024 * 1024,
        "model3.npz": 4 * 1024 * 1024, "metrics.json": 65536,
    })
    manifest = json.loads(files["manifest.json"])
    hashes = {name: sha256(files[name]) for name in MODEL_FILES}
    if manifest != {"format": 1, "model": "svc", "files": hashes}:
        raise ValueError("Не совпадают контрольные суммы пакета LinearSVC")
    metrics = json.loads(files["metrics.json"])
    if not isinstance(metrics, dict) or not list(metrics_rows(metrics)):
        raise ValueError("В пакете отсутствуют метрики LinearSVC")

    # Внутренний формат сохраняет совместимость с выпущенным адаптером.
    read_archive(BytesIO(files["model3.npz"]), {
        "idf.npy": 32000 * 4 + 4096, "weights.npy": 32000 * 8 + 4096,
    })
    names = {"model3.json": "svc.json", "model3.npz": "svc.npz",
             "metrics.json": "metrics.json"}
    destination.mkdir()
    for name, internal in names.items():
        (destination / internal).write_bytes(files[name])
    (destination / "manifest.json").write_bytes(json_bytes({
        "files": {
            "svc.json": hashes["model3.json"], "svc.npz": hashes["model3.npz"],
        },
    }))
    LinearSVCAdapter(destination)
    return metrics


def save_candidate(root, candidate):
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        stage = Path(work) / "model"
        shutil.copytree(candidate, stage)
        LinearSVCAdapter(stage)
        target = root / uuid4().hex
        stage.rename(target)
    return target


def write_selection(root, current, previous):
    def entry(selection):
        if selection is None:
            return None
        name, path, _ = selection
        return {"name": name, "package": path.name if path else None}

    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        stage = Path(work) / "selection.json"
        with stage.open("wb") as stream:
            stream.write(json_bytes({
                "current": entry(current), "previous": entry(previous),
            }))
            stream.flush()
            os.fsync(stream.fileno())
        stage.replace(root / "selection.json")


def read_selection(root):
    path = root / "selection.json"
    if not path.is_file():
        return None, None
    data = json.loads(path.read_bytes())

    def entry(value):
        if value is None:
            return None
        name = value["name"]
        package = value["package"]
        if name != "svc-local":
            known = (None, "svc", "model1", "model2")
            if name not in known or package is not None:
                raise ValueError("Недопустимый сохранённый режим модели")
            return name, None, {}
        if (not isinstance(package, str)
                or not re.fullmatch(r"[a-f0-9]{32}", package)):
            raise ValueError("Недопустимый идентификатор сохранённого пакета")
        saved = root / package
        LinearSVCAdapter(saved)
        metrics = json.loads((saved / "metrics.json").read_bytes())
        if not list(metrics_rows(metrics)):
            raise ValueError("Нет метрик сохранённого пакета")
        return name, saved, metrics

    return entry(data["current"]), entry(data["previous"])
