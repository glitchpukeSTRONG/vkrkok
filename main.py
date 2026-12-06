"""Точка входа локального приложения EduAudit."""

import os
import sys
from multiprocessing import freeze_support
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.ui import Window


def main():
    if sys.argv[1:2] == ["--train-svc"]:
        from ml.svc_training import main as train

        del sys.argv[1]
        return train()
    if sys.argv[1:2] == ["--train-legacy"]:
        from ml.train import main as train

        del sys.argv[1]
        return train()
    app = QApplication(sys.argv)
    app.setApplicationName("EduAudit")
    state = None
    if getattr(sys, "frozen", False):
        local_appdata = os.environ.get(
            "LOCALAPPDATA", Path.home() / "AppData/Local",
        )
        state = Path(local_appdata) / "EduAudit"
    window = Window(Path(__file__).resolve().parent, state)
    window.show()
    return app.exec()


if __name__ == "__main__":
    freeze_support()
    sys.exit(main())
