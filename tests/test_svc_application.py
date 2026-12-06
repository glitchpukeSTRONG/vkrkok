import csv
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from threading import Event

import pytest
from openpyxl import load_workbook

from app.audit import inspect_page
from app.export import HEADERS, export
from app.fetcher import Reply
from app.models import SVC_DIR, SVC_KEY, LinearSVCAdapter, load_model
from app.storage import History

ROOT = Path(__file__).resolve().parents[1]
RUSSIAN = (
    "Лекция объясняет строение минералов. Рассмотрим образцы, сравним их свойства "
    "и объясним, как состав влияет на твёрдость и форму кристаллов."
)
ENGLISH = (
    "This lesson explains how a binary search works. Compare the target to the middle "
    "element and use the result to discard the half that cannot contain the target."
)


@pytest.fixture(scope="module")
def model():
    return load_model(ROOT / "models" / SVC_DIR, SVC_KEY)


class Recorded:
    def __init__(self, html):
        self.html = html.encode()

    def fetch(self, url, _):
        return Reply(url, 200, {"content-type": "text/html; charset=utf-8"}, self.html)


@pytest.mark.parametrize("body", (RUSSIAN, ENGLISH))
def test_svc_audit_uses_bilingual_evidence_without_a_probability(model, body):
    source = Recorded(f"<title>Exercises</title><main><h1>Method</h1><p>{body}</p></main>")
    result, page = inspect_page(1, "https://example.org/lesson", source, model, Event())
    expected = model.margins([asdict(page)])[0]
    assert result.outcome == "Оценено"
    assert result.probability is None
    assert f"{expected:.6f}" in result.value_reason
    assert result.decision == ("Выше порога модели" if expected >= model.threshold else "Ниже порога модели")


@pytest.mark.parametrize(("body", "reason"), [
    ("A brief heading", "15 слов"),
    ("漢字大學課程例題知識必修教學內容的論述 " * 20, "нет признаков"),
])
def test_svc_refuses_insufficient_inputs(model, body, reason):
    row, _ = inspect_page(1, "https://example.org/", Recorded(f"<main>{body}</main>"), model, Event())
    assert row.decision == "Недостаточно данных"
    assert row.probability is None and reason in row.value_reason


def test_svc_history_and_exports_keep_probability_empty(model, tmp_path):
    row, _ = inspect_page(1, "https://example.org/", Recorded(f"<main>{ENGLISH}</main>"), model, Event())
    history = History(tmp_path / "history.sqlite3")
    run = history.begin(1, model)
    history.save(run, row)
    data = history.search(run_id=run)
    assert data[0]["probability"] is None and data[0]["model"].startswith("svc/")
    csv_path, xlsx = tmp_path / "audit.csv", tmp_path / "audit.xlsx"
    export(csv_path, data)
    export(xlsx, data)
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        exported = next(csv.DictReader(handle, delimiter=";"))
    assert exported[HEADERS["probability"]] == ""
    assert "LinearSVC" in exported[HEADERS["value_reason"]]
    with xlsx.open("rb") as handle:
        sheet = load_workbook(handle).active
        assert sheet.cell(2, list(HEADERS).index("probability") + 1).value is None


def test_svc_metadata_integrity(tmp_path):
    shutil.copytree(ROOT / "models" / SVC_DIR, tmp_path, dirs_exist_ok=True)
    with (tmp_path / "svc.json").open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="целостность метаданных"):
        LinearSVCAdapter(tmp_path)


def test_training_entrypoint_matches_frozen_command():
    run = subprocess.run([sys.executable, "main.py", "--train-legacy", "--help"],
                         cwd=ROOT, capture_output=True, timeout=30, check=True)
    assert b"--dataset" in run.stdout and b"--cat-device" in run.stdout
