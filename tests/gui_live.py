"""Интеграционный прогон настоящего окна с разрешённым публичным источником."""

import json
import tempfile
from pathlib import Path
from time import monotonic, sleep

from openpyxl import load_workbook
from PySide6.QtWidgets import QApplication

from app.export import export
from app.ui import Window

PAGE = "https://teach-in.ru/course/Osnovi_algebri"


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "reports" / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    qt = QApplication([])
    with tempfile.TemporaryDirectory(dir=root / "local", prefix="gui-live-") as tmp:
        window = Window(Path(tmp))
        window.root = root
        window.refresh_models()
        window.show()
        qt.processEvents()
        window.urls.setPlainText(f"{PAGE}\n{PAGE}#дубликат\nошибочный адрес")
        measurements = {}
        for name in ("model1", "model2"):
            index = window.models.findData(name)
            assert index > 0
            window.models.setCurrentIndex(index)
            window.tabs.setCurrentIndex(0)
            window.start.click()
            assert window.worker
            end = monotonic() + 50
            while window.worker is not None and monotonic() < end:
                qt.processEvents()
                sleep(0.02)
            assert window.worker is None, "Живой аудит не завершился в срок"
            assert len(window.results.rows) == 2 and window.progress.value() == 2
            idx, row = next(
                (i, r) for i, r in enumerate(window.results.rows) if r["http"] == 200
            )
            assert (
                row["model"].startswith(name + "/") and row["probability"] is not None
            )
            window.results.table.selectRow(idx)
            qt.processEvents()
            assert window.results.detail.toPlainText().strip()
            measurements[name] = {
                k: row[k]
                for k in (
                    "model",
                    "http",
                    "outcome",
                    "seconds",
                    "probability",
                    "decision",
                )
            }
        window.results.detail.hide()
        qt.processEvents()
        assert window.grab().save(str(out / "audit.png"))
        window.tabs.setCurrentIndex(1)
        window.filter.setCurrentIndex(window.filter.findData("Оценено"))
        window.query.setText("АЛГЕБРЫ")
        window.search()
        assert len(window.previous.rows) == 2
        path = Path(tmp) / "audit.xlsx"
        export(path, window.previous.rows)
        with path.open("rb") as f:
            book = load_workbook(f)
            assert book.active["B2"].hyperlink.target == PAGE
        window.previous.table.selectRow(0)
        qt.processEvents()
        assert window.previous.detail.toPlainText().strip()
        window.previous.detail.hide()
        qt.processEvents()
        assert window.grab().save(str(out / "history.png"))
        window.tabs.setCurrentIndex(2)
        qt.processEvents()
        assert window.grab().save(str(out / "models.png"))
        window.close()
        (root / "reports" / "gui_smoke.json").write_text(
            json.dumps(
                {
                    "url": PAGE,
                    "qt_platform": qt.platformName(),
                    "results": measurements,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(
            f"OK ({qt.platformName()}): пакет, обе модели, карточка, история, фильтр, XLSX"
        )


if __name__ == "__main__":
    main()
