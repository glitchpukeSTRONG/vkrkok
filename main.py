"""Точка входа локального приложения EduAudit."""

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.ui import Window


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("EduAudit")
    window = Window(Path(__file__).resolve().parent)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
