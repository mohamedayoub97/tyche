"""Lens calibration from chessboard views (Zhang 2000; Hartley & Zisserman 2004) and undistortion."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class ChessboardCalibrator:
    def __init__(self, pattern: tuple[int, int] = (9, 6), square_mm: float = 25.0):
        self.pattern, self.square = pattern, square_mm
        self.obj, self.img, self.size = [], [], None
        g = np.zeros((pattern[0] * pattern[1], 3), np.float32)
        g[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
        self.grid = g

    def add(self, frame_bgr: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, self.pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return False
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        self.obj.append(self.grid); self.img.append(corners); self.size = gray.shape[::-1]
        return True

    @property
    def n_views(self) -> int:
        return len(self.img)

    def solve(self) -> dict:
        if self.n_views < 5:
            raise ValueError("at least 5 chessboard views are required")
        rms, K, dist, _, _ = cv2.calibrateCamera(self.obj, self.img, self.size, None, None)
        return dict(rms=float(rms), K=K.tolist(), dist=dist.ravel().tolist(), size=list(self.size), views=self.n_views)


def save(cal: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(cal, indent=2))


class Undistorter:
    def __init__(self, cal: dict):
        K, d = np.array(cal["K"]), np.array(cal["dist"])
        w, h = cal["size"]
        self.maps = cv2.initUndistortRectifyMap(K, d, None, K, (w, h), cv2.CV_16SC2)
        self.size = (w, h)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if (frame.shape[1], frame.shape[0]) != self.size:
            return frame
        return cv2.remap(frame, self.maps[0], self.maps[1], cv2.INTER_LINEAR)


def load(path: str) -> Undistorter | None:
    p = Path(path)
    if path and p.exists():
        return Undistorter(json.loads(p.read_text()))
    return None
