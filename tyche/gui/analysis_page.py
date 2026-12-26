"""Live / uploaded-clip analysis page: video + tracking, 3D estimate, probability read-out, timeline, frame review."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSlider,
                               QSplitter, QVBoxLayout, QWidget, QPlainTextEdit)

from ..config import CLIPS_DIR, COIN_CLASSES, DICE_CLASSES
from ..features import speed_sizes_per_s
from ..physics.rigid import DIE_FACES
from . import theme as T
from .context import Ctx
from .widgets import ProbBars, SceneView, Timeline, VideoView, bgr_to_qimage
from .workers import AnalysisWorker, SourceWorker


def panel(title: str, inner: QWidget) -> QFrame:
    f = QFrame(); f.setObjectName("panel")
    l = QVBoxLayout(f); l.setContentsMargins(10, 8, 10, 10); l.setSpacing(6)
    h = QLabel(title.upper()); h.setObjectName("h2"); l.addWidget(h); l.addWidget(inner, 1)
    return f


def rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


class AnalysisPage(QWidget):
    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx
        self.mode = "coin"
        self.worker: SourceWorker | None = None
        self.aworker: AnalysisWorker | None = None
        self.obs, self.result, self.uid, self.clip_path, self.cap = [], None, None, "", None
        self.trail: list = []
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self):
        root = QVBoxLayout(self); root.setContentsMargins(12, 10, 12, 10); root.setSpacing(8)
        bar = QHBoxLayout(); bar.setSpacing(6)
        self.mode_box = QComboBox(); self.mode_box.addItems(["Coin", "Dice"]); self.mode_box.currentIndexChanged.connect(self._mode_changed)
        self.btn_open = QPushButton("Open video"); self.btn_open.clicked.connect(self.open_video)
        self.btn_cam = QPushButton("Start camera"); self.btn_cam.clicked.connect(self.toggle_camera)
        self.btn_rec = QPushButton("Begin recording"); self.btn_rec.setEnabled(False); self.btn_rec.clicked.connect(self.toggle_recording)
        self.btn_roi = QPushButton("Select region"); self.btn_roi.setCheckable(True); self.btn_roi.toggled.connect(self._roi_mode)
        self.btn_clear_roi = QPushButton("Clear region"); self.btn_clear_roi.clicked.connect(self._clear_roi)
        self.view_box = QComboBox(); self.view_box.addItems(["Coin view: from above", "Coin view: side-on"])
        self.view_box.setCurrentIndex(0 if self.ctx.settings.coin_view == "above" else 1); self.view_box.currentIndexChanged.connect(self._view_changed)
        self.chk_bounce = QCheckBox("Lands on a surface"); self.chk_bounce.setChecked(self.ctx.settings.bounce_mode)
        self.chk_bounce.toggled.connect(self._bounce_changed)
        for w in (QLabel("Mode"), self.mode_box, self.btn_open, self.btn_cam, self.btn_rec, self.btn_roi, self.btn_clear_roi, self.view_box, self.chk_bounce):
            bar.addWidget(w)
        bar.addStretch(1); root.addLayout(bar)
        self.video = VideoView(); self.video.roiChanged.connect(self._roi_set)
        self.scene = SceneView()
        # result card
        card = QWidget(); cl = QVBoxLayout(card); cl.setContentsMargins(0, 0, 0, 0); cl.setSpacing(6)
        self.lbl_top = QLabel("No estimate"); self.lbl_top.setObjectName("big")
        self.lbl_state = QLabel(""); self.lbl_state.setObjectName("chip")
        self.bars = ProbBars()
        self.txt_diag = QPlainTextEdit(); self.txt_diag.setReadOnly(True); self.txt_diag.setMaximumHeight(120)
        self.confirm_row = QHBoxLayout(); self.confirm_btns: list[QPushButton] = []
        cl.addWidget(self.lbl_top); cl.addWidget(self.lbl_state, 0, Qt.AlignLeft); cl.addWidget(self.bars); cl.addWidget(self.txt_diag)
        lab = QLabel("Confirm the actual result"); lab.setObjectName("dim"); cl.addWidget(lab); cl.addLayout(self.confirm_row)
        self.lbl_saved = QLabel(""); self.lbl_saved.setObjectName("dim"); cl.addWidget(self.lbl_saved)
        self._build_confirm()
        top = QSplitter(Qt.Horizontal)
        top.addWidget(panel("Camera / replay", self.video)); top.addWidget(panel("3D reconstruction", self.scene)); top.addWidget(panel("Prediction", card))
        top.setSizes([620, 420, 340])
        # review row
        rv = QWidget(); rl = QHBoxLayout(rv); rl.setContentsMargins(0, 0, 0, 0)
        self.btn_prev = QPushButton("Previous frame"); self.btn_next = QPushButton("Next frame")
        self.slider = QSlider(Qt.Horizontal); self.slider.setEnabled(False)
        self.lbl_frame = QLabel("Frame -"); self.lbl_frame.setObjectName("dim"); self.lbl_frame.setMinimumWidth(240)
        self.btn_prev.clicked.connect(lambda: self.slider.setValue(self.slider.value() - 1)); self.btn_next.clicked.connect(lambda: self.slider.setValue(self.slider.value() + 1))
        self.slider.valueChanged.connect(self.show_frame)
        for w in (self.btn_prev, self.slider, self.btn_next, self.lbl_frame):
            rl.addWidget(w, 1 if w is self.slider else 0)
        self.timeline = Timeline()
        v = QSplitter(Qt.Vertical); v.addWidget(top)
        lower = QWidget(); ll = QVBoxLayout(lower); ll.setContentsMargins(0, 0, 0, 0); ll.addWidget(rv); ll.addWidget(panel("Analysis timeline", self.timeline), 1)
        v.addWidget(lower); v.setSizes([520, 260])
        root.addWidget(v, 1)

    def _build_confirm(self):
        while self.confirm_row.count():
            w = self.confirm_row.takeAt(0).widget()
            if w:
                w.hide(); w.setParent(None); w.deleteLater()      # no ghost buttons left behind while the delete is pending
        self.confirm_btns = []
        for i, c in enumerate(COIN_CLASSES if self.mode == "coin" else DICE_CLASSES):
            b = QPushButton(c); b.setEnabled(self.uid is not None); b.clicked.connect(lambda _, k=i: self.confirm(k))
            self.confirm_row.addWidget(b); self.confirm_btns.append(b)

    # ------------------------------------------------------------------ controls
    def _mode_changed(self, i):
        self.mode = "coin" if i == 0 else "dice"
        self._build_confirm()
        self.bars.set_values([], [])
        self.lbl_top.setText("No estimate")

    def _view_changed(self, i):
        self.ctx.settings.coin_view = "above" if i == 0 else "side"; self.ctx.settings.save()

    def _bounce_changed(self, v):
        self.ctx.settings.bounce_mode = v; self.ctx.settings.save()

    def _roi_mode(self, on):
        self.video.select_mode = on

    def _roi_set(self, x, y, w, h):
        if self.worker: self.worker.set_roi((x, y, w, h))
        self.btn_roi.setChecked(False)

    def _clear_roi(self):
        self.video.roi = None; self.video.update()
        if self.worker: self.worker.set_roi(None)

    def _start(self, source, realtime: bool, record: bool = False):
        if self.worker and self.worker.isRunning():
            self.worker.stop(); self.worker.wait(2000)
        path = str(CLIPS_DIR / f"cam_{time.strftime('%Y%m%d_%H%M%S')}.mp4") if record else None
        self.worker = SourceWorker(source, self.ctx.settings, self.video.roi, path, self.ctx.undistort, realtime, self.mode)
        self.worker.frame.connect(self.on_frame); self.worker.stats.connect(self.on_stats)
        self.worker.clip.connect(self.on_clip); self.worker.failed.connect(self.on_failed)
        self.trail = []; self.result = None; self.uid = None
        self._build_confirm(); self.slider.setEnabled(False)
        self.ctx.status.emit("processing", "Tracking")
        self.worker.start()

    def open_video(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Open video", "", "Video (*.mp4 *.avi *.mov *.mkv *.webm);;All files (*)")
        if fn:
            self.btn_cam.setText("Start camera"); self.btn_rec.setEnabled(False)
            self._start(fn, realtime=False)

    def toggle_camera(self):
        if self.worker and self.worker.isRunning() and not isinstance(self.worker.source, str):
            self.worker.stop(); self.btn_cam.setText("Start camera"); self.btn_rec.setEnabled(False); self.ctx.status.emit("camera", "Camera off")
            return
        self._start(self.ctx.settings.camera_index, realtime=True, record=True)
        self.btn_cam.setText("Stop camera"); self.btn_rec.setEnabled(True)
        self.ctx.status.emit("camera", f"Camera {self.ctx.settings.camera_index}")

    def toggle_recording(self):
        if not self.worker: return
        if self.btn_rec.text() == "Begin recording":
            self.worker.start_recording(); self.btn_rec.setText("End recording and analyse")
        else:
            self.worker.end_recording(); self.btn_rec.setText("Begin recording"); self.btn_rec.setEnabled(False); self.btn_cam.setText("Start camera")

    # ------------------------------------------------------------------ worker callbacks
    def on_frame(self, img, o, idx):
        self.ctx.last_frame = self.worker.last_frame if self.worker else None
        if o.found:
            self.trail.append((o.cx, o.cy)); self.trail = self.trail[-400:]
        bb = o.bbox if o.found else None
        self.video.set_frame(img, bb, self.trail, f"frame {idx}   t {o.t if o.t < 1e5 else 0:.3f} s   tracking {o.quality:.2f}   sharpness {o.sharp:.0f}")

    def on_stats(self, proc_fps, src_fps, res):
        self.ctx.proc_fps = proc_fps
        self.ctx.status.emit("fps", f"{src_fps:.0f} fps in / {proc_fps:.0f} fps processed  {res}")

    def on_failed(self, msg):
        self.ctx.status.emit("processing", "Idle")
        QMessageBox.warning(self, "Video source", msg)

    def on_clip(self, obs, path, fps):
        self.ctx.status.emit("processing", "Analysing")
        if isinstance(self.worker.source, str):
            dest = CLIPS_DIR / f"clip_{time.strftime('%Y%m%d_%H%M%S')}{Path(path).suffix}"
            try: shutil.copy2(path, dest); path = str(dest)
            except OSError: pass
        self.clip_path, self.obs, self.fps = path, obs, fps
        self.aworker = AnalysisWorker(self.ctx.engine, obs, self.mode, self.chk_bounce.isChecked())
        self.aworker.done.connect(self.on_result); self.aworker.failed.connect(self.on_failed)
        self.aworker.start()

    def on_result(self, res):
        self.ctx.status.emit("processing", "Idle")
        self.result = res
        pred, raw = res["prediction"], res["raw"]
        self.uid = self.ctx.store.add_trial(self.mode, self.ctx.settings.last_experiment, raw, res["crops"], self.chk_bounce.isChecked(), pred.to_dict(),
                                            bool(pred.diagnostics.get("at_rest", False)), "video", self.clip_path, pred.model_versions)
        self.ctx.trialsChanged.emit()
        self._build_confirm()
        self.show_prediction(pred)
        speed = speed_sizes_per_s(raw)
        d = pred.diagnostics
        ev = [("apex", d["apex_t"], T.ACCENT2)] if "apex_t" in d else []
        if "t_land" in d: ev.append(("landing (est.)", d["t_land"], T.WARN))
        self.timeline.set_data(raw, speed, res["evolution"], ev, self.mode)
        self.slider.blockSignals(True); self.slider.setRange(0, len(raw) - 1); self.slider.setValue(len(raw) - 1); self.slider.blockSignals(False)
        self.slider.setEnabled(True)
        self.update_scene(raw, pred, len(raw) - 1)
        self.show_frame(len(raw) - 1)
        self.lbl_saved.setText(f"Saved as trial {self.uid}; waiting for the confirmed result.")

    def show_prediction(self, pred):
        self.lbl_top.setText(pred.top if not pred.uncertain else f"{pred.top}?")
        self.bars.set_values(pred.classes, pred.probs, pred.uncertain)
        self.lbl_state.setText("UNCERTAIN" if pred.uncertain else f"confidence {100 * pred.confidence:.0f}%")
        self.lbl_state.setStyleSheet(f"color:{T.WARN if pred.uncertain else T.OK};")
        lines = []
        for r in pred.reasons: lines.append(f"- {r}")
        for n in pred.notes: lines.append(f"* {n}")
        for k, v in pred.components.items():
            pr = "excluded" if v["probs"] is None else " ".join(f"{x:.2f}" for x in v["probs"])
            lines.append(f"{k:8s} {pr}   {v['note']}")
        d = pred.diagnostics
        lines.append(f"frames {d['n_frames']}  fps {d['fps']:.0f}  tracking {d['mean_quality']:.2f}  latency {pred.latency_ms:.0f} ms")
        if "omega_rev_s" in d: lines.append(f"spin {d['omega_rev_s']:.1f} rev/s  frames per half-period {d['spp']:.1f}  scale {d['scale_px_per_m']:.0f} px/m")
        self.txt_diag.setPlainText("\n".join(lines))

    def update_scene(self, raw, pred, k: int):
        d = pred.diagnostics
        if self.mode == "coin":
            xy = np.c_[raw.x[:k + 1] - raw.x[0], -(raw.y[:k + 1] - raw.y[0]), np.zeros(k + 1)]
            top = int(np.argmax(pred.probs))
            if self.ctx.settings.coin_view == "side" and "phi_last" in d:
                phi, ka = d["phi_last"], d.get("kappa", 1.0); a = np.arccos(np.clip(ka, 0, 1))
                n = np.array([np.sin(phi) * np.sin(a), -np.sin(phi) * np.cos(a), np.cos(phi)])
                R = rot_between(np.array([0, 0, 1.0]), n)
                status = f"estimated coin orientation at frame {k}"
            else:
                R = np.eye(3) if top == 0 else np.diag([-1.0, 1.0, -1.0])      # tails up: half-turn about y keeps the art upright
                status = (f"{pred.top} face up" if not pred.uncertain else "face not determined: showing heads as a placeholder")
            self.scene.set_scene("coin", xy, np.zeros((0, 3)), R, xy[-1] if len(xy) else np.zeros(3), status, top)
        elif self.mode == "dice":
            s = np.median(raw.size[:k + 1]) + 1e-6
            trk = np.c_[(raw.x[:k + 1] - raw.x[0]) * 0.016 / s, (raw.y[0] - raw.y[:k + 1]) * 0.016 / s, np.zeros(k + 1)]
            top = int(np.argmax(pred.probs))
            R = rot_between(DIE_FACES[top], np.array([0, 0, 1.0]))
            self.scene.set_scene("dice", trk, np.zeros((0, 3)), R, trk[-1], f"upper face {top + 1} (yaw not observable)", top)

    # ------------------------------------------------------------------ frame review
    def show_frame(self, k: int):
        if not self.result or not self.clip_path: return
        raw, off = self.result["raw"], self.result["offset"]
        k = int(np.clip(k, 0, len(raw) - 1))
        if self.cap is None or getattr(self, "_cap_path", "") != self.clip_path:
            self.cap = cv2.VideoCapture(self.clip_path); self._cap_path = self.clip_path
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, k + off)
        ok, f = self.cap.read()
        o = self.obs[k + off]
        if ok:
            self.video.set_frame(bgr_to_qimage(f), o.bbox if o.found else None, [(q.cx, q.cy) for q in self.obs[off:k + off + 1] if q.found],
                                 f"frame {k + off} / {len(self.obs) - 1}   t {raw.t[k]:.3f} s")
        evo = self.result["evolution"]
        e = [x for x in evo if x["n"] <= k + 1]
        txt = f"Frame {k + off}   t {raw.t[k]:.3f} s"
        if e:
            cls = COIN_CLASSES if self.mode == "coin" else DICE_CLASSES
            txt += f"   prediction with {e[-1]['n']} frames: {cls[int(np.argmax(e[-1]['probs']))]} {100 * max(e[-1]['probs']):.0f}%{'  (uncertain)' if e[-1]['uncertain'] else ''}"
        self.lbl_frame.setText(txt)
        self.timeline.set_cursor(raw.t[k])
        self.update_scene(raw, self.result["prediction"], k)

    # ------------------------------------------------------------------ feedback
    def confirm(self, label: int):
        if not self.uid: return
        self.ctx.store.set_label(self.uid, label, "user")
        pred = self.result["prediction"]
        right = int(np.argmax(pred.probs)) == label
        cls = COIN_CLASSES if self.mode == "coin" else DICE_CLASSES
        self.lbl_saved.setText(f"Recorded actual result: {cls[label]}. The estimate was {'correct' if right else 'wrong'} "
                               f"({'flagged uncertain' if pred.uncertain else 'not flagged uncertain'}). Trial {self.uid} added to the training set.")
        self.ctx.trialsChanged.emit()
