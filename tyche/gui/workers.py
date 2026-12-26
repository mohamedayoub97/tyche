"""Background threads: camera/video acquisition + tracking, analysis (CNN + physics + networks), and training.
Nothing heavy ever runs on the GUI thread."""
from __future__ import annotations

import subprocess
import sys
import time
import traceback
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from ..config import ROOT, Settings
from ..vision.tracker import FrameObs, Tracker, to_raw
from .widgets import bgr_to_qimage


class SourceWorker(QThread):
    frame = Signal(object, object, int)            # QImage, FrameObs, index
    stats = Signal(float, float, str)              # processing fps, measured source fps, resolution
    clip = Signal(object, str, float)              # list[FrameObs], clip path, fps
    failed = Signal(str)

    def __init__(self, source, settings: Settings, roi=None, record_path: str | None = None, undistort=None, realtime: bool = False, mode: str = "coin"):
        super().__init__()
        self.source, self.cfg, self.roi, self.record_path = source, settings, roi, record_path
        self.undistort, self.realtime = undistort, realtime
        self._stop = False; self._rec = isinstance(source, str); self._rec_started = isinstance(source, str)
        self.last_frame: np.ndarray | None = None
        self.tracker = Tracker(roi, mode=mode)

    def stop(self): self._stop = True
    def start_recording(self): self.obs, self._rec = [], True; self._rec_started = False
    def end_recording(self): self._rec = False
    def set_roi(self, roi): self.tracker.set_roi(roi)

    def run(self):
        is_file = isinstance(self.source, str)
        cap = cv2.VideoCapture(self.source if is_file else int(self.source))
        if not cap.isOpened():
            self.failed.emit(f"Cannot open {'file' if is_file else 'camera'} {self.source}"); return
        if not is_file:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.cam_width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.cam_height)
            cap.set(cv2.CAP_PROP_FPS, self.cfg.cam_fps)
        nominal = cap.get(cv2.CAP_PROP_FPS) or 0.0
        file_fps = nominal if (is_file and nominal > 1) else 30.0
        obs: list[FrameObs] = []
        self.obs = obs
        writer, clip_path, idx, t_last_emit, t0, n_proc = None, "", 0, 0.0, time.perf_counter(), 0
        t_start = None
        try:
            while not self._stop:
                ok, f = cap.read()
                if not ok:
                    break
                if self.undistort is not None:
                    f = self.undistort(f)
                self.last_frame = f
                t = idx / file_fps if is_file else time.perf_counter()
                if t_start is None: t_start = t
                o = self.tracker.process(f, t)
                n_proc += 1
                if self._rec:
                    if not self._rec_started:
                        self._rec_started = True; obs = self.obs = []
                        writer = None
                    obs.append(o)
                    if self.record_path and writer is None:
                        h, w = f.shape[:2]
                        writer = cv2.VideoWriter(self.record_path, cv2.VideoWriter_fourcc(*"mp4v"), max(nominal, 30.0), (w, h))
                    if writer is not None:
                        writer.write(f)
                elif writer is not None:
                    break
                now = time.perf_counter()
                if now - t_last_emit > 1 / 25 or idx == 0:
                    t_last_emit = now
                    self.frame.emit(bgr_to_qimage(f), o, idx)
                    el = now - t0
                    self.stats.emit(n_proc / el if el > 0 else 0.0, (idx + 1) / (t - t_start) if (t - t_start) > 0 and not is_file else file_fps,
                                    f"{f.shape[1]}x{f.shape[0]}")
                if is_file and self.realtime:
                    time.sleep(max(0.0, 1 / file_fps - 0.001))
                idx += 1
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            cap.release()
            if writer is not None:
                writer.release(); clip_path = self.record_path or ""
        if len(obs) >= 2:
            fps = file_fps if is_file else (len(obs) - 1) / max(obs[-1].t - obs[0].t, 1e-6)
            self.clip.emit(obs, self.source if is_file else clip_path, float(fps))


class AnalysisWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, engine, obs: list[FrameObs], mode: str, bounce: bool, evolution: bool = True):
        super().__init__()
        self.engine, self.obs, self.mode, self.bounce, self.evolution = engine, obs, mode, bounce, evolution

    def run(self):
        try:
            raw, crops = to_raw(self.obs[1:] if len(self.obs) > 3 else self.obs)
            probs = self.engine.frame_evidence(self.mode, crops, raw.pips)
            if probs is not None:
                raw = raw.with_probs(probs)
            pred = self.engine.analyze(raw, self.mode, self.bounce)
            evo = self.engine.evolution(raw, self.mode, self.bounce) if self.evolution else []
            self.done.emit(dict(raw=raw, crops=crops, prediction=pred, evolution=evo, offset=1 if len(self.obs) > 3 else 0))
        except Exception:
            self.failed.emit(traceback.format_exc())


class FunctionWorker(QThread):
    """Runs `fn(log, should_stop)` in a thread and streams its log lines."""
    log = Signal(str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable):
        super().__init__()
        self.fn = fn; self._stop = False

    def stop(self): self._stop = True

    def run(self):
        try:
            self.finished_ok.emit(self.fn(self.log.emit, lambda: self._stop))
        except Exception as e:
            self.failed.emit(f"{e}")


def run_pretraining(modes: list[str], coin: int, dice: int, epochs: int, log, stop) -> str:
    """Runs scripts/pretrain.py stage by stage in a subprocess (keeps the GUI and this process light)."""
    stages = ["sim", "gru", "tcn", "motion", "frame", "stack"]
    for m in modes:
        for st in stages:
            if stop():
                return "stopped"
            log(f"--- {m}: {st}")
            p = subprocess.Popen([sys.executable, "-m", "scripts.pretrain", "--mode", m, "--stage", st, "--coin", str(coin), "--dice", str(dice),
                                  "--epochs", str(epochs)], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                log(line.rstrip())
            if p.wait() != 0:
                raise RuntimeError(f"stage {m}/{st} failed")
    return "done"
