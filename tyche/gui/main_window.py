from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from .analysis_page import AnalysisPage
from .context import Ctx
from .pages import DatasetPage, PerformancePage, ReplayPage, SettingsPage, TrainingPage


class MainWindow(QMainWindow):
    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle("Tyché")
        root = QWidget(); root.setObjectName("root"); self.setCentralWidget(root)
        v = QVBoxLayout(root); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        top = QWidget(); top.setObjectName("panel"); tl = QHBoxLayout(top); tl.setContentsMargins(14, 0, 14, 0)
        name = QLabel("TYCHÉ"); name.setObjectName("h1"); tl.addWidget(name); tl.addSpacing(18)
        self.stack = QStackedWidget(); self.nav: list[QPushButton] = []
        pages = [("Analysis", AnalysisPage(ctx)), ("Replay", ReplayPage(ctx)), ("Dataset", DatasetPage(ctx)), ("Training", TrainingPage(ctx)),
                 ("Performance", PerformancePage(ctx)), ("Settings", SettingsPage(ctx))]
        for i, (t, p) in enumerate(pages):
            b = QPushButton(t); b.setObjectName("nav"); b.setCheckable(True); b.clicked.connect(lambda _, k=i: self.go(k)); tl.addWidget(b); self.nav.append(b); self.stack.addWidget(p)
        tl.addStretch(1)
        self.exp = QLineEdit(ctx.settings.last_experiment); self.exp.setFixedWidth(200); self.exp.setToolTip("Active experiment"); self.exp.editingFinished.connect(self._exp)
        self.chips = {k: QLabel(t) for k, t in (("camera", "Camera off"), ("fps", "0 fps"), ("processing", "Idle"), ("model", ""))}
        tl.addWidget(QLabel("Experiment")); tl.addWidget(self.exp)
        for c in self.chips.values(): c.setObjectName("chip"); tl.addWidget(c)
        v.addWidget(top); v.addWidget(self.stack, 1)
        ctx.status.connect(lambda k, t: self.chips[k].setText(t) if k in self.chips else None)
        ctx.modelsChanged.connect(self._model_chip); self._model_chip(); self.go(0)

    def go(self, i):
        self.stack.setCurrentIndex(i)
        for k, b in enumerate(self.nav): b.setChecked(k == i)

    def _exp(self):
        self.ctx.settings.last_experiment = self.exp.text() or "Untitled experiment"; self.ctx.settings.save()

    def _model_chip(self):
        st = self.ctx.engine.status()
        n = len([k for k in st if not k.startswith(("stack", "markov"))])
        src = "real-tuned" if any("real" in v["trained_on"] for v in st.values()) else "synthetic pre-trained"
        self.chips["model"].setText(f"{n} models, {src}" if n else "No trained models")

    def closeEvent(self, e):
        a = self.stack.widget(0)
        if a.worker and a.worker.isRunning(): a.worker.stop(); a.worker.wait(2000)
        super().closeEvent(e)
