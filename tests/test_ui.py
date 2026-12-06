import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from app.fetcher import FetchError, Reply
from app.ui import Window


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


def until(qt, predicate, seconds=15):
    end = time.monotonic() + seconds
    while not predicate() and time.monotonic() < end:
        qt.processEvents()
        time.sleep(0.01)
    assert predicate()


def test_audit_history_cancel(qt, tmp_path, monkeypatch):
    w = Window(tmp_path)
    w.show()
    assert w.models.count() == 1 and w.train.isEnabled()
    w.start.click()
    assert "Введите" in w.status.text()
    w.urls.setPlainText("https://example.org/a\nhttps://example.org/a\nошибка")

    def get(_self, url, stop):
        if url == "ошибка":
            raise FetchError("Ошибка адреса", "Проверка", url)
        return Reply(url, 403, {}, b"")

    monkeypatch.setattr("app.fetcher.Fetcher.fetch", get)
    w.start.click()
    worker = w.worker
    w.start_audit()
    assert w.worker is worker
    until(qt, lambda: w.worker is None)
    assert len(w.results.rows) == 2 and w.progress.value() == 2
    w.results.table.selectRow(0)
    assert w.results.detail.toPlainText()
    w.tabs.setCurrentIndex(1)
    w.filter.setCurrentIndex(w.filter.findData("Отказ в доступе"))
    assert len(w.previous.rows) == 1
    w.query.setText("нет")
    w.search()
    assert w.previous.rows == []
    w.tabs.setCurrentIndex(0)

    def slow(_self, url, stop):
        stop.wait(10)
        raise FetchError("Остановлено", "Прервано", url)

    monkeypatch.setattr("app.fetcher.Fetcher.fetch", slow)
    w.start.click()
    w.stop.click()
    until(qt, lambda: w.worker is None)
    assert w.history.runs()[0]["state"] == "Остановлена"
    w.close()


def test_training_error_and_cancel(qt, tmp_path):
    w = Window(tmp_path)
    w.dataset.setText("https://wrong.example/data")
    w.train.click()
    assert w.training is None and "идентификатор" in w.log.toPlainText()
    # Запускаем настоящий дочерний Python без сети: отсутствующий в tmp_path ml вернёт ошибку.
    w.dataset.setText("org/test")
    w.train.click()
    active = w.training
    w.start_training()
    assert w.training is active
    until(qt, lambda: w.training is None)
    assert "кодом" in w.log.toPlainText()
    w.train.click()
    w.cancel_training()
    until(qt, lambda: w.training is None)
    w.close()


def test_real_model_selection(qt, tmp_path):
    root = Path(__file__).resolve().parents[1]
    if not (root / "reports/metrics.json").exists():
        pytest.skip("Ещё нет опубликованного обучения")
    w = Window(tmp_path)
    w.root = root
    w.refresh_models()
    assert w.models.currentData() == "svc"
    assert "знаковая оценка" in w.stats.toPlainText()
    for name in ("model1", "model2"):
        w.models.setCurrentIndex(w.models.findData(name))
        assert w.models.currentData() == name
        assert w.models.currentText() == w.active_model.text()
        assert "Accuracy" in w.stats.toPlainText()
    w.close()


def test_svc_candidate_requires_validation_and_explicit_activation(qt, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from app.svc_package import write_package

    root = Path(__file__).resolve().parents[1]
    window = Window(root, tmp_path)
    path = tmp_path / "model3.zip"
    write_package(path, root / "models/linear-svc", window.svc_stats())

    window.stage_svc_package(path)
    assert not window.apply_svc.isEnabled()
    assert window.models.currentData() == "svc"

    # Успешная валидация разрешает отдельное действие применения.
    window.stage_svc_package(path, verified=True)
    assert window.apply_svc.isEnabled() and window.models.currentData() == "svc"
    monkeypatch.setattr("app.ui.QMessageBox.question", lambda *_: QMessageBox.StandardButton.No)
    window.apply_svc.click()
    assert window.models.currentData() == "svc"
    monkeypatch.setattr("app.ui.QMessageBox.question", lambda *_: QMessageBox.StandardButton.Yes)
    window.apply_svc.click()
    assert window.models.currentData() == "svc-local"
    selection = tmp_path / "svc-models/selection.json"
    saved = selection.read_bytes()
    window.close()
    window = Window(root, tmp_path)
    assert window.models.currentData() == "svc-local"
    assert window.rollback_svc.isEnabled()
    assert selection.read_bytes() == saved
    window.rollback_svc.click()
    assert window.models.currentData() == "svc"

    window.stage_svc_package(path, verified=True)
    (window.svc_candidate / "svc.json").write_text("{}", encoding="utf-8")
    window.apply_svc.click()
    assert "Ошибка активации кандидата" in window.log.toPlainText()
    assert window.models.currentData() == "svc"
    window.close()
    window = Window(root, tmp_path)
    assert window.models.currentData() == "svc"
    assert not window.rollback_svc.isEnabled()
    window.close()


def test_svc_selection_survives_abrupt_application_exit(qt, tmp_path):
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    script = """
import os
import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication, QMessageBox
from app.ui import Window
from app.svc_package import write_package
root, profile = map(Path, sys.argv[1:])
app = QApplication([])
window = Window(root, profile)
package = profile / 'model3.zip'
write_package(package, root / 'models/linear-svc', window.svc_stats())
window.stage_svc_package(package, verified=True)
QMessageBox.question = lambda *_: QMessageBox.StandardButton.Yes
window.apply_svc_candidate()
assert window.models.currentData() == 'svc-local'
os._exit(47)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(root), str(tmp_path)],
        cwd=root, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, timeout=45,
    )
    assert proc.returncode == 47
    window = Window(root, tmp_path)
    assert window.models.currentData() == "svc-local"
    assert window.rollback_svc.isEnabled()
    window.rollback_svc.click()
    assert window.models.currentData() == "svc"
    window.close()


def test_context_csv_survives_import_history_and_detail(qt, tmp_path, monkeypatch):
    path = tmp_path / "input.csv"
    path.write_text("Дисциплина;Подпись из РПД;URL в РПД\nИнформатика;Сайт проекта;www.example.org\n", encoding="utf-8-sig")
    monkeypatch.setattr("app.ui.QFileDialog.getOpenFileName", lambda *_: (str(path), ""))
    monkeypatch.setattr(
        "app.fetcher.Fetcher.fetch",
        lambda _, url, stop: Reply(url, 200, {"content-type": "text/html"},
                                   "<title>Проект</title><article>О проекте</article>".encode()),
    )
    w = Window(tmp_path)
    w.import_urls()
    w.start_audit()
    until(qt, lambda: w.worker is None)
    assert w.results.rows[0]["purpose"] == "Соответствует подписи"
    assert w.results.rows[0]["review"] == "Без отметки"
    w.tabs.setCurrentIndex(1)
    w.previous.table.selectRow(0)
    detail = w.previous.detail.toPlainText()
    assert "Информатика" in detail and "Сайт проекта" in detail
    assert "Образовательная ценность · Недостаточно данных" in detail
    w.close()
