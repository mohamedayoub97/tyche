"""Observation containers and the per-frame feature tensor shared by the vision pipeline,
the synthetic generator and the neural networks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import COIN_COLS, DICE_COLS


@dataclass
class RawObs:
    """Per-frame measurements of one trial (all arrays have length T)."""
    t: np.ndarray                 # seconds since the first frame
    x: np.ndarray                 # centroid, pixels / FRAME_H
    y: np.ndarray                 # centroid (image rows grow downward), pixels / FRAME_H
    size: np.ndarray              # sqrt(mask area) or silhouette major axis, pixels / FRAME_H
    aspect: np.ndarray            # minor/major axis of the silhouette in [0,1]
    lum: np.ndarray               # mean grey level inside the mask in [0,1]
    quality: np.ndarray           # tracking confidence in [0,1]; 0 means the frame was not tracked
    probs: np.ndarray | None = None   # (T,K) FrameCNN probabilities (coin K=3, dice K=7)
    pips: np.ndarray | None = None    # (T,6) pip-counting probabilities for dice (rows of zeros: no reading)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def fps(self) -> float:
        d = np.diff(self.t)
        return float(1.0 / np.median(d)) if len(d) and np.median(d) > 0 else 0.0

    def prefix(self, n: int) -> "RawObs":
        return RawObs(self.t[:n], self.x[:n], self.y[:n], self.size[:n], self.aspect[:n], self.lum[:n],
                      self.quality[:n], None if self.probs is None else self.probs[:n],
                      None if self.pips is None else self.pips[:n])

    def with_probs(self, probs: np.ndarray) -> "RawObs":
        return RawObs(self.t, self.x, self.y, self.size, self.aspect, self.lum, self.quality, probs, self.pips)


def speed_sizes_per_s(raw: RawObs) -> np.ndarray:
    """Centroid speed in object sizes per second (scale-free motion intensity)."""
    t, x, y, s = raw.t, raw.x, raw.y, np.maximum(raw.size, 1e-4)
    dt = np.maximum(np.diff(t, prepend=t[0] - 1.0 / max(raw.fps, 1.0)), 1e-4)
    d = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    return d / s / dt


def assemble_features(raw: RawObs, mode: str, bounce: bool) -> np.ndarray:
    """Stack raw measurements into the (T, D) float32 matrix described by COIN_COLS / DICE_COLS."""
    cols = COIN_COLS if mode == "coin" else DICE_COLS
    k = 3 if mode == "coin" else 7
    T = len(raw)
    probs = raw.probs if raw.probs is not None else np.full((T, k), 1.0 / k)
    dt = np.diff(raw.t, prepend=raw.t[0] - (raw.t[1] - raw.t[0] if T > 1 else 0.0))
    f = np.zeros((T, len(cols)), np.float32)
    f[:, 0] = dt
    f[:, 1], f[:, 2], f[:, 3] = raw.x, raw.y, raw.size
    f[:, 4], f[:, 5] = raw.aspect, raw.lum
    f[:, 6] = speed_sizes_per_s(raw)
    f[:, 7:7 + k] = probs
    f[:, 7 + k] = raw.quality
    f[:, 8 + k] = float(bounce)
    return f


def decim_idx(n: int, max_len: int = 128) -> np.ndarray:
    """Indices kept when a sequence longer than max_len is decimated (the last frame is always kept)."""
    if n <= max_len:
        return np.arange(n)
    stride = int(np.ceil(n / max_len))
    return np.arange(n - 1, -1, -stride)[::-1]


def net_input(feats: np.ndarray, mode: str, max_len: int = 128) -> np.ndarray:
    """Normalise and (if needed) decimate a feature matrix for the temporal networks.
    Positions are made relative to the first frame so absolute placement does not matter,
    luminance is centred by its causal running mean so the lighting level does not matter."""
    idx = decim_idx(len(feats), max_len)
    t_cum = np.cumsum(feats[:, 0])
    f = feats[idx].copy()
    if len(idx) != len(feats):
        f[:, 0] = np.diff(t_cum[idx], prepend=t_cum[idx[0]] - f[0, 0])
    f[:, 1] = (f[:, 1] - f[0, 1]) * 5
    f[:, 2] = (f[:, 2] - f[0, 2]) * 5
    f[:, 3] = f[:, 3] * 10
    cm = np.cumsum(f[:, 5]) / np.arange(1, len(f) + 1)
    f[:, 5] = (f[:, 5] - cm) * 10
    f[:, 0] = f[:, 0] * 100
    f[:, 6] = np.clip(f[:, 6], 0, 50) / 10
    return f.astype(np.float32)
