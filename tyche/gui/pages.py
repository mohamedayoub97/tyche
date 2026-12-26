"""Replay, dataset, training, performance and settings pages."""
from __future__ import annotations

import csv
import json
import time

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QPlainTextEdit, QPushButton, QSlider, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from ..config import COIN_CLASSES, DICE_CLASSES
from ..features import speed_sizes_per_s
from ..learn import pipeline
from ..learn.evaluation import classification_report
from ..vision import calibration
from ..config import DATA_DIR
from . import theme as T
from .analysis_page import panel
from .context import Ctx
from .widgets import ConfusionView, Timeline, VideoView, bgr_to_qimage
from .workers import FunctionWorker, run_pretraining


def classes(mode): return COIN_CLASSES if mode == "coin" else DICE_CLASSES


def fill(table: QTableWidget, headers: list[str], rows: list[list]):
    table.setColumnCount(len(headers)); table.setHorizontalHeaderLabels(headers); table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            table.setItem(r, c, QTableWidgetItem("" if v is None else str(v)))
    table.resizeColumnsToContents(); table.horizontalHeader().setStretchLastSection(True)


def make_table() -> QTableWidget:
    t = QTableWidget(); t.setSelectionBehavior(QAbstractItemView.SelectRows); t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setAlternatingRowColors(True); t.verticalHeader().setVisible(False); return t


def pred_of(row: dict):
    return json.loads(row["prediction"]) if row["prediction"] else None


# ====================================================================== replay
class ReplayPage(QWidget):
    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx; self.rows: list[dict] = []; self.raw = None; self.obs_cap = None; self.timer = QTimer(self); self.timer.timeout.connect(self._tick)
        root = QHBoxLayout(self); root.setContentsMargins(12, 10, 12, 10)
        self.table = make_table(); self.table.itemSelectionChanged.connect(self.select)
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.table)
        self.video = VideoView(); self.slider = QSlider(Qt.Horizontal); self.slider.valueChanged.connect(self.show_frame)
        self.btn_play = QPushButton("Play"); self.btn_play.clicked.connect(self.toggle_play)
        self.btn_re = QPushButton("Re-analyse with active models"); self.btn_re.clicked.connect(self.reanalyse)
        self.info = QPlainTextEdit(); self.info.setReadOnly(True); self.info.setMaximumHeight(110)
        self.timeline = Timeline()
        r = QWidget(); rl = QVBoxLayout(r); rl.setContentsMargins(0, 0, 0, 0)
        ctl = QHBoxLayout(); ctl.addWidget(self.btn_play); ctl.addWidget(self.slider, 1); ctl.addWidget(self.btn_re)
        rl.addWidget(panel("Replay", self.video), 3); rl.addLayout(ctl); rl.addWidget(self.info); rl.addWidget(panel("Timeline", self.timeline), 2)
        s = QSplitter(Qt.Horizontal); s.addWidget(panel("Historical experiments", left)); s.addWidget(r); s.setSizes([520, 760])
        root.addWidget(s); ctx.trialsChanged.connect(self.refresh); self.refresh()

    def refresh(self):
        self.rows = self.ctx.store.trials()
        out = []
        for r in self.rows:
            p = pred_of(r); cls = classes(r["mode"])
            out.append([r["uid"], r["created"][5:16], r["mode"], p["top"] if p else "-", f"{100 * p['confidence']:.0f}%" if p else "-",
                        cls[r["label"]] if r["label"] is not None else "unconfirmed", r["source"]])
        fill(self.table, ["Trial", "Date", "Mode", "Predicted", "Conf.", "Actual", "Source"], out)

    def select(self):
        i = self.table.currentRow()
        if i < 0 or i >= len(self.rows): return
        row = self.rows[i]; self.row = row
        self.raw, _ = self.ctx.store.load_arrays(row["uid"])
        self.cap = cv2.VideoCapture(row["clip_path"]) if row["clip_path"] else None
        self.slider.blockSignals(True); self.slider.setRange(0, len(self.raw) - 1); self.slider.setValue(0); self.slider.blockSignals(False)
        self.timeline.set_data(self.raw, speed_sizes_per_s(self.raw), None, None, row["mode"])
        p = pred_of(row)
        self.info.setPlainText(f"Trial {row['uid']}  ({row['mode']}, {row['source']}, {row['n_frames']} frames, {row['fps']:.0f} fps, split {row['split']})\n"
                               + (f"Stored prediction: {p['top']} {100 * p['confidence']:.0f}%  uncertain={p['uncertain']}\n" + "\n".join("- " + x for x in p["reasons"]) if p else "No stored prediction")
                               + f"\nActual: {classes(row['mode'])[row['label']] if row['label'] is not None else 'not confirmed'}")
        self.show_frame(0)

    def show_frame(self, k):
        if self.raw is None: return
        if self.cap is not None and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, k + (1 if len(self.raw) + 1 <= self.cap.get(cv2.CAP_PROP_FRAME_COUNT) else 0))
            ok, f = self.cap.read()
            if ok:
                tr = [(self.raw.x[j] * 720, self.raw.y[j] * 720) for j in range(k + 1) if self.raw.quality[j] > 0.3]
                s = self.raw.size[k] * 720
                bb = (int(self.raw.x[k] * 720 - s / 2), int(self.raw.y[k] * 720 - s / 2), int(s), int(s)) if self.raw.quality[k] > 0.3 else None
                self.video.set_frame(bgr_to_qimage(f), bb, tr, f"frame {k + 1} / {len(self.raw)}   t {self.raw.t[k]:.3f} s")
        else:
            self.video.set_frame(None); self.video.message = "Clip file not available"
        self.timeline.set_cursor(self.raw.t[k])

    def toggle_play(self):
        if self.timer.isActive(): self.timer.stop(); self.btn_play.setText("Play")
        else: self.timer.start(max(int(1000 * np.median(np.diff(self.raw.t))) if self.raw is not None and len(self.raw) > 2 else 33, 15)); self.btn_play.setText("Pause")

    def _tick(self):
        if self.slider.value() >= self.slider.maximum(): self.timer.stop(); self.btn_play.setText("Play"); return
        self.slider.setValue(self.slider.value() + 1)

    def reanalyse(self):
        if self.raw is None: return
        row = self.row
        _, crops = self.ctx.store.load_arrays(row["uid"])
        eng = self.ctx.engine
        probs = eng.frame_evidence(row["mode"], crops, self.raw.pips)
        raw = self.raw.with_probs(probs) if probs is not None else self.raw
        pred = eng.analyze(raw, row["mode"], bool(row["bounce"]))
        evo = eng.evolution(raw, row["mode"], bool(row["bounce"]))
        self.timeline.set_data(raw, speed_sizes_per_s(raw), evo, None, row["mode"])
        self.info.appendPlainText(f"\nRe-analysis with active models: {pred.top} {100 * pred.confidence:.0f}% uncertain={pred.uncertain}")


# ====================================================================== dataset
class DatasetPage(QWidget):
    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx; self.rows: list[dict] = []
        root = QVBoxLayout(self); root.setContentsMargins(12, 10, 12, 10)
        self.summary = QLabel(); self.summary.setObjectName("dim")
        self.table = make_table()
        bar = QHBoxLayout()
        self.cmb_mode = QComboBox(); self.cmb_mode.addItems(["All", "Coin", "Dice"]); self.cmb_mode.currentIndexChanged.connect(self.refresh)
        self.cmb_label = QComboBox(); self.btn_set = QPushButton("Set actual result"); self.btn_clear = QPushButton("Remove result")
        self.btn_del = QPushButton("Delete trial"); self.btn_csv = QPushButton("Export index (CSV)")
        self.btn_set.clicked.connect(self.set_label); self.btn_clear.clicked.connect(lambda: self.set_label(None)); self.btn_del.clicked.connect(self.delete); self.btn_csv.clicked.connect(self.export)
        self.table.itemSelectionChanged.connect(self._sel)
        for w in (QLabel("Mode"), self.cmb_mode, self.cmb_label, self.btn_set, self.btn_clear, self.btn_del, self.btn_csv): bar.addWidget(w)
        bar.addStretch(1)
        root.addWidget(panel("Dataset (splits are assigned per experiment, never per frame)", self.summary)); root.addLayout(bar); root.addWidget(self.table, 1)
        ctx.trialsChanged.connect(self.refresh); self.refresh()

    def _mode(self): return {0: None, 1: "coin", 2: "dice"}[self.cmb_mode.currentIndex()]

    def refresh(self):
        self.rows = self.ctx.store.trials(self._mode())
        c = self.ctx.store.counts()
        self.summary.setText("   ".join(f"{m}: {v['total']} trials, {v['labeled']} confirmed (train {v['train']}, val {v['val']}, test {v['test']})" for m, v in c.items()))
        out = []
        for r in self.rows:
            p = pred_of(r); cls = classes(r["mode"])
            out.append([r["uid"], r["created"], r["experiment"], r["mode"], r["source"], r["n_frames"], f"{r['fps']:.0f}", r["split"],
                        p["top"] if p else "-", cls[r["label"]] if r["label"] is not None else "unconfirmed", r["label_source"] or ""])
        fill(self.table, ["Trial", "Created", "Experiment", "Mode", "Source", "Frames", "FPS", "Split", "Predicted", "Actual", "Label by"], out)
        self._sel()

    def _sel(self):
        i = self.table.currentRow()
        mode = self.rows[i]["mode"] if 0 <= i < len(self.rows) else (self._mode() or "coin")
        self.cmb_label.clear(); self.cmb_label.addItems(classes(mode))

    def _uid(self):
        i = self.table.currentRow()
        return self.rows[i]["uid"] if 0 <= i < len(self.rows) else None

    def set_label(self, v=False):
        u = self._uid()
        if u: self.ctx.store.set_label(u, None if v is None else self.cmb_label.currentIndex(), "user"); self.ctx.trialsChanged.emit()

    def delete(self):
        u = self._uid()
        if u and QMessageBox.question(self, "Delete trial", f"Delete trial {u} and its files?") == QMessageBox.Yes:
            self.ctx.store.delete(u); self.ctx.trialsChanged.emit()

    def export(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Export dataset index", "tyche_dataset.csv", "CSV (*.csv)")
        if fn:
            with open(fn, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["uid", "created", "experiment", "mode", "source", "frames", "fps", "split", "label", "npz", "clip"])
                for r in self.ctx.store.trials():
                    w.writerow([r["uid"], r["created"], r["experiment"], r["mode"], r["source"], r["n_frames"], r["fps"], r["split"], r["label"], r["npz_path"], r["clip_path"]])


# ====================================================================== training
class TrainingPage(QWidget):
    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx; self.worker = None
        root = QHBoxLayout(self); root.setContentsMargins(12, 10, 12, 10)
        form = QWidget(); f = QFormLayout(form)
        self.mode = QComboBox(); self.mode.addItems(["coin", "dice"])
        self.epochs = QSpinBox(); self.epochs.setRange(1, 200); self.epochs.setValue(8)
        self.ewc = QCheckBox("Elastic weight consolidation"); self.ewc.setChecked(True)
        self.lam = QDoubleSpinBox(); self.lam.setRange(0, 1e5); self.lam.setValue(100)
        self.replay = QDoubleSpinBox(); self.replay.setRange(0, 20); self.replay.setValue(2.0)
        self.n_sim = QSpinBox(); self.n_sim.setRange(50, 5000); self.n_sim.setValue(400)
        self.btn_ft = QPushButton("Fine-tune on confirmed trials"); self.btn_ft.setObjectName("primary"); self.btn_ft.clicked.connect(self.finetune)
        self.btn_pre = QPushButton("Run synthetic pre-training (both modes)"); self.btn_pre.clicked.connect(self.pretrain)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False); self.btn_stop.clicked.connect(lambda: self.worker and self.worker.stop())
        self.status = QLabel(""); self.status.setObjectName("dim"); self.status.setWordWrap(True)
        for lab, w in (("Mode", self.mode), ("Epochs", self.epochs), ("", self.ewc), ("EWC lambda", self.lam), ("Replay ratio (synthetic : real)", self.replay), ("Synthetic trials", self.n_sim)):
            f.addRow(lab, w)
        f.addRow(self.btn_ft); f.addRow(self.btn_pre); f.addRow(self.btn_stop); f.addRow(self.status)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        self.runs = make_table(); self.models = make_table(); self.btn_act = QPushButton("Activate selected version (roll back / forward)")
        self.btn_act.clicked.connect(self.activate)
        right = QSplitter(Qt.Vertical)
        right.addWidget(panel("Training log", self.log)); right.addWidget(panel("Training history", self.runs))
        mw = QWidget(); ml = QVBoxLayout(mw); ml.setContentsMargins(0, 0, 0, 0); ml.addWidget(self.models); ml.addWidget(self.btn_act)
        right.addWidget(panel("Model versions", mw)); right.setSizes([220, 160, 220])
        root.addWidget(panel("Retraining controls", form), 0); root.addWidget(right, 1)
        ctx.modelsChanged.connect(self.refresh); ctx.trialsChanged.connect(self.refresh); self.refresh()

    def refresh(self):
        runs = self.ctx.store.runs()
        fill(self.runs, ["When", "Model", "Version", "Promoted", "Train", "Val", "Metrics"],
             [[r["created"], r["model"], r["version"], "yes" if r["promoted"] else "no", r["n_train"], r["n_val"], r["metrics"]] for r in runs])
        rows, self._mv = [], []
        for n in self.ctx.registry.names():
            for v, m in self.ctx.registry.versions(n).items():
                rows.append([n, v, "active" if self.ctx.registry.active(n) == v else "", m.get("trained_on", ""), m.get("created", ""), m.get("parent", "")]); self._mv.append((n, v))
        fill(self.models, ["Model", "Version", "State", "Trained on", "Created", "Parent"], rows)
        c = self.ctx.store.counts()[self.mode.currentText()]
        self.status.setText(f"{c['labeled']} confirmed {self.mode.currentText()} trials (train {c['train']}, val {c['val']}, test {c['test']}). "
                            f"Fine-tuning needs {self.ctx.settings.retrain_min_trials} confirmed training trials and 3 validation trials.")

    def activate(self):
        i = self.models.currentRow()
        if 0 <= i < len(self._mv):
            n, v = self._mv[i]; self.ctx.registry.set_active(n, v); self.ctx.reload_models()

    def _run(self, fn):
        self.btn_ft.setEnabled(False); self.btn_pre.setEnabled(False); self.btn_stop.setEnabled(True); self.log.clear()
        self.ctx.status.emit("processing", "Training")
        self.worker = FunctionWorker(fn)
        self.worker.log.connect(self.log.appendPlainText)
        self.worker.finished_ok.connect(self._done); self.worker.failed.connect(self._fail)
        self.worker.start()

    def _end(self):
        self.btn_ft.setEnabled(True); self.btn_pre.setEnabled(True); self.btn_stop.setEnabled(False); self.ctx.status.emit("processing", "Idle")
        self.ctx.reload_models()

    def _done(self, r): self.log.appendPlainText(f"finished: {r if isinstance(r, str) else json.dumps(r, default=str)}"); self._end()
    def _fail(self, m): self.log.appendPlainText(f"ERROR: {m}"); self._end()

    def finetune(self):
        mode = self.mode.currentText()
        self._run(lambda log, stop: pipeline.retrain(self.ctx.store, self.ctx.registry, self.ctx.settings, mode, epochs=self.epochs.value(), use_ewc=self.ewc.isChecked(),
                                                      ewc_lambda=self.lam.value(), replay_ratio=self.replay.value(), log=log, stop=stop))

    def pretrain(self):
        n = self.n_sim.value()
        self._run(lambda log, stop: run_pretraining(["coin", "dice"], n, n, self.epochs.value(), log, stop))


# ====================================================================== performance
class PerformancePage(QWidget):
    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx
        root = QVBoxLayout(self); root.setContentsMargins(12, 10, 12, 10)
        bar = QHBoxLayout()
        self.mode = QComboBox(); self.mode.addItems(["coin", "dice"]); self.split = QComboBox(); self.split.addItems(["all", "test", "val", "train"])
        self.mode.currentIndexChanged.connect(self.refresh); self.split.currentIndexChanged.connect(self.refresh)
        bar.addWidget(QLabel("Mode")); bar.addWidget(self.mode); bar.addWidget(QLabel("Split")); bar.addWidget(self.split); bar.addStretch(1)
        self.head = QLabel(); self.head.setWordWrap(True)
        self.metrics = QPlainTextEdit(); self.metrics.setReadOnly(True)
        self.cm = ConfusionView(); self.rel = pg.PlotWidget(title="Reliability (confidence vs accuracy)")
        self.synth = make_table()
        grid = QGridLayout(); grid.addWidget(panel("Measured on confirmed real trials", self.metrics), 0, 0); grid.addWidget(panel("Confusion", self.cm), 0, 1)
        grid.addWidget(panel("Calibration", self.rel), 0, 2); grid.addWidget(panel("Simulation hold-out recorded at pre-training (NOT real footage)", self.synth), 1, 0, 1, 3)
        root.addLayout(bar); root.addWidget(self.head); root.addLayout(grid, 1)
        ctx.trialsChanged.connect(self.refresh); ctx.modelsChanged.connect(self.refresh); self.refresh()

    def refresh(self):
        mode = self.mode.currentText(); sp = self.split.currentText()
        rows = [r for r in self.ctx.store.trials(mode, labeled=True, split=None if sp == "all" else sp) if r["prediction"]]
        K = len(classes(mode))
        self.cm.set_matrix(np.zeros((0, 0)), []); self.rel.clear()
        if not rows:
            self.metrics.setPlainText("No confirmed trials with stored predictions for this selection.\nNo performance number is shown until real data exist.")
            self.head.setText("")
        else:
            P = np.array([pred_of(r)["probs"] for r in rows]); y = np.array([r["label"] for r in rows])
            rep = classification_report(P, y, K)
            lat = [pred_of(r)["latency_ms"] for r in rows]
            unc = np.array([pred_of(r)["uncertain"] for r in rows])
            cls = classes(mode)
            txt = [f"experiments {rep['n']}   accuracy {100 * rep['accuracy']:.1f}%   macro F1 {rep['macro_f1']:.3f}",
                   f"NLL {rep['nll']:.3f}   Brier {rep['brier']:.3f}   ECE {rep['ece']:.3f}",
                   f"flagged uncertain {int(unc.sum())} / {len(unc)};  accuracy on not-flagged {100 * np.mean(P[~unc].argmax(1) == y[~unc]):.1f}%" if (~unc).any() else "all predictions were flagged uncertain",
                   f"inference latency {np.mean(lat):.0f} ms (mean)   live processing {self.ctx.proc_fps:.0f} fps (last session)", ""]
            for i, c in enumerate(cls):
                txt.append(f"{c:6s} precision {rep['precision'][i]:.3f}  recall {rep['recall'][i]:.3f}  F1 {rep['f1'][i]:.3f}")
            self.metrics.setPlainText("\n".join(txt))
            self.cm.set_matrix(rep["confusion"], cls)
            self.rel.plot([0, 1], [0, 1], pen=pg.mkPen(T.LINE, style=Qt.DashLine))
            if rep["reliability"]:
                self.rel.plot([b["conf"] for b in rep["reliability"]], [b["acc"] for b in rep["reliability"]], pen=pg.mkPen(T.ACCENT, width=1.5), symbol="o", symbolBrush=T.ACCENT)
            self.head.setText(f"Small samples give wide uncertainty: with n = {rep['n']} the 95% interval on accuracy is roughly +/- {100 * 1.96 * np.sqrt(max(rep['accuracy'] * (1 - rep['accuracy']), 0.01) / rep['n']):.0f} points.")
        out = []
        for n in self.ctx.registry.names():
            if not n.endswith(mode): continue
            m = self.ctx.registry.meta(n); ev = m.get("eval_synthetic_holdout", {})
            for k, v in ev.items():
                out.append([n, self.ctx.registry.active(n), m.get("trained_on", ""), k, f"{100 * v['accuracy']:.1f}%", f"{v['nll']:.3f}", f"{v['ece']:.3f}", v["n"]])
        fill(self.synth, ["Model", "Version", "Trained on", "Evaluation", "Accuracy", "NLL", "ECE", "n"], out)


# ====================================================================== settings
class SettingsPage(QWidget):
    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx; s = ctx.settings; self.cal = None
        root = QHBoxLayout(self); root.setContentsMargins(12, 10, 12, 10)
        f = QWidget(); fl = QFormLayout(f)
        self.cam = QSpinBox(); self.cam.setRange(0, 16); self.cam.setValue(s.camera_index)
        self.res = QComboBox(); self.res.addItems(["640x480", "1280x720", "1920x1080"]); self.res.setCurrentText(f"{s.cam_width}x{s.cam_height}")
        self.fps = QSpinBox(); self.fps.setRange(5, 1000); self.fps.setValue(s.cam_fps)
        self.dev = QComboBox(); self.dev.addItems(["cpu", "cuda"]); self.dev.setCurrentText(s.device)
        self.light = QCheckBox("Light comes from above (enables the shading cue for spin direction)"); self.light.setChecked(s.light_above)
        self.surf = QSpinBox(); self.surf.setRange(-1, 4000); self.surf.setValue(int(s.surface_y_px))
        self.minf = QSpinBox(); self.minf.setRange(3, 100); self.minf.setValue(s.min_frames)
        self.conf = QDoubleSpinBox(); self.conf.setRange(0.5, 0.99); self.conf.setSingleStep(0.05); self.conf.setValue(s.conf_threshold)
        self.dis = QDoubleSpinBox(); self.dis.setRange(0.01, 1.0); self.dis.setSingleStep(0.05); self.dis.setValue(s.disagreement_threshold)
        self.qual = QDoubleSpinBox(); self.qual.setRange(0.0, 1.0); self.qual.setSingleStep(0.05); self.qual.setValue(s.min_quality)
        self.omax = QDoubleSpinBox(); self.omax.setRange(50, 1000); self.omax.setValue(s.omega_max)
        self.rmin = QSpinBox(); self.rmin.setRange(4, 500); self.rmin.setValue(s.retrain_min_trials)
        for lab, w in (("Camera index", self.cam), ("Resolution", self.res), ("Requested FPS", self.fps), ("Compute device", self.dev), ("", self.light),
                       ("Landing surface row (px, -1 = launch height)", self.surf), ("Minimum tracked frames", self.minf),
                       ("Confidence threshold", self.conf), ("Disagreement threshold (nats)", self.dis), ("Minimum tracking quality", self.qual),
                       ("Spin search limit (rad/s)", self.omax), ("Min. confirmed trials to retrain", self.rmin)):
            fl.addRow(lab, w)
        self.btn_save = QPushButton("Save settings"); self.btn_save.setObjectName("primary"); self.btn_save.clicked.connect(self.save)
        self.btn_scan = QPushButton("Detect cameras"); self.btn_scan.clicked.connect(self.scan)
        fl.addRow(self.btn_scan); fl.addRow(self.btn_save)
        self.out = QPlainTextEdit(); self.out.setReadOnly(True)
        calw = QWidget(); cl = QVBoxLayout(calw)
        self.btn_cap = QPushButton("Capture chessboard view (9x6 inner corners)"); self.btn_cap.clicked.connect(self.capture)
        self.btn_solve = QPushButton("Solve and save lens calibration"); self.btn_solve.clicked.connect(self.solve)
        self.btn_load = QPushButton("Load calibration file"); self.btn_load.clicked.connect(self.load_cal)
        self.lbl_cal = QLabel("Calibration: none"); self.lbl_cal.setObjectName("dim")
        for w in (self.btn_cap, self.btn_solve, self.btn_load, self.lbl_cal): cl.addWidget(w)
        cl.addStretch(1)
        enw = QWidget(); el = QVBoxLayout(enw)
        self.face_box = QComboBox(); self.face_box.addItems(["heads", "tails"])
        self.btn_enrol = QPushButton("Enrol a photo of this face (crop of the coin)"); self.btn_enrol.clicked.connect(self.enrol_face)
        self.lbl_enrol = QLabel(""); self.lbl_enrol.setObjectName("dim"); self.lbl_enrol.setWordWrap(True)
        for w_ in (QLabel("Face"), self.face_box, self.btn_enrol, self.lbl_enrol): el.addWidget(w_)
        self._enrol_count()
        hw = QPlainTextEdit(); hw.setReadOnly(True)
        hw.setPlainText("Hardware limits\n\nA coin thrown by hand spins at roughly 20 to 50 revolutions per second. The silhouette of a coin repeats every half turn, "
                        "so at least 4 frames per half turn are needed: about 160 to 400 frames per second. A 30 fps webcam cannot resolve this; "
                        "the estimator then reports aliasing and a flat posterior instead of a confident answer.\n\n"
                        "Use a fixed camera, a short exposure (1/1000 s or faster) with strong diffuse light, the camera axis perpendicular to the throw plane for coins "
                        "and a top-down view for dice, and a plain contrasting background. The live status bar shows the measured input and processing rates.")
        right = QVBoxLayout(); right.addWidget(panel("Lens calibration", calw)); right.addWidget(panel("Coin faces", enw)); right.addWidget(panel("Camera guidance", hw), 1)
        root.addWidget(panel("Settings", f), 1); rw = QWidget(); rw.setLayout(right); root.addWidget(rw, 1)
        self.cal_obj = calibration.ChessboardCalibrator()

    def save(self):
        s = self.ctx.settings
        w, h = (int(v) for v in self.res.currentText().split("x"))
        s.camera_index, s.cam_width, s.cam_height, s.cam_fps, s.device = self.cam.value(), w, h, self.fps.value(), self.dev.currentText()
        s.light_above, s.surface_y_px, s.min_frames = self.light.isChecked(), float(self.surf.value()), self.minf.value()
        s.conf_threshold, s.disagreement_threshold, s.min_quality, s.omega_max, s.retrain_min_trials = self.conf.value(), self.dis.value(), self.qual.value(), self.omax.value(), self.rmin.value()
        s.save(); self.ctx.reload_models()
        QMessageBox.information(self, "Settings", "Settings saved.")

    def scan(self):
        found = []
        for i in range(5):
            c = cv2.VideoCapture(i)
            if c.isOpened(): found.append(f"index {i}: {int(c.get(3))}x{int(c.get(4))} @ {c.get(5):.0f} fps")
            c.release()
        QMessageBox.information(self, "Cameras", "\n".join(found) if found else "No camera found (indices 0 to 4).")

    def capture(self):
        if self.ctx.last_frame is None:
            QMessageBox.information(self, "Calibration", "Start the camera on the Analysis page first."); return
        ok = self.cal_obj.add(self.ctx.last_frame.copy())
        self.lbl_cal.setText(f"{self.cal_obj.n_views} views captured" + ("" if ok else "  (chessboard not found in this frame)"))

    def solve(self):
        try:
            cal = self.cal_obj.solve()
        except ValueError as e:
            QMessageBox.warning(self, "Calibration", str(e)); return
        p = DATA_DIR / "calibration.json"; calibration.save(cal, p)
        self.ctx.settings.calibration_file = str(p); self.ctx.settings.save(); self.ctx.undistort = calibration.Undistorter(cal)
        self.lbl_cal.setText(f"Calibrated: reprojection RMS {cal['rms']:.3f} px from {cal['views']} views")

    def _enrol_count(self):
        from ..vision.coinfaces import get_matcher
        m = get_matcher(reload=True)
        self.lbl_enrol.setText(f"{len(m.refs['heads'])} heads and {len(m.refs['tails'])} tails references. Both faces are needed to read a resting coin; "
                               "use a sharp close-up of each face (any rotation).")

    def enrol_face(self):
        from ..vision.coinfaces import enrol
        fn, _ = QFileDialog.getOpenFileName(self, "Photo of the coin face", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if fn:
            img = cv2.imread(fn)
            if img is None:
                QMessageBox.warning(self, "Enrol", "Cannot read this image."); return
            enrol(img, self.face_box.currentText(), f"user_{int(time.time())}")
            self._enrol_count()

    def load_cal(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Calibration file", "", "JSON (*.json)")
        if fn:
            self.ctx.undistort = calibration.load(fn); self.ctx.settings.calibration_file = fn; self.ctx.settings.save(); self.lbl_cal.setText(f"Loaded {fn}")
