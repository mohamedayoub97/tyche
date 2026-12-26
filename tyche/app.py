"""Application entry point (used by `python main.py`, `python -m tyche` and the `tyche` console script)."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from .gui.context import Ctx
from .gui.main_window import MainWindow
from .gui.theme import QSS


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)
    ctx = Ctx()
    window = MainWindow(ctx)
    window.resize(1500, 900)
    window.show()
    return app.exec()
