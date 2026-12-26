"""Shared application context: settings, store, registry, engine and cross-page signals."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..config import Settings, ensure_dirs
from ..engine import Engine
from ..learn.registry import Registry
from ..storage import Store


class Ctx(QObject):
    trialsChanged = Signal()
    modelsChanged = Signal()
    status = Signal(str, str)        # key, text  (camera / fps / processing / model)

    def __init__(self):
        super().__init__()
        ensure_dirs()
        self.settings = Settings.load()
        self.store = Store()
        self.registry = Registry()
        self.engine = Engine(self.registry, self.settings)
        self.last_frame = None
        self.proc_fps = 0.0
        self.undistort = None

    def reload_models(self):
        self.registry = Registry()
        self.engine = Engine(self.registry, self.settings)
        self.modelsChanged.emit()
