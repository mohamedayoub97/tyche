"""SYNTHETIC data: physics-simulated trials and rendered glyph crops.

Everything produced here is labelled `source="synthetic"`. It pre-trains the networks so they start with
sensible dynamics priors (simulation-based inference); it is NOT real footage and accuracies measured on it
are accuracies on simulation only. Real performance is measured only on confirmed trials (see learn.evaluation).
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import CROP, FRAME_H
from .features import RawObs
from .physics.rigid import DIE_FACES, Trajectory, make_coin, make_die, qrot, random_toss, simulate

CAM_COIN = np.array([0.0, 1.0, 0.0])    # side view: camera on +Y looking toward -Y, image up = +Z
CAM_DICE = np.array([0.0, 0.0, 1.0])    # top view


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sample_trial(kind: str, rng: np.random.Generator, bounce: bool | None = None):
    """Simulate one toss; returns (body, trajectory, launch dict) or None if the body ended on an edge."""
    bounce = bool(rng.random() < 0.5) if bounce is None else bounce
    body = make_coin() if kind == "coin" else make_die()
    if kind == "die":
        bounce = True
    c = random_toss(body, rng, bounce)
    tr = simulate(body, c["p0"], c["v0"], c["q0"], c["wb0"], caught_z=c["caught_z"], t_max=2.6 if kind == "coin" else 2.2)
    if tr.outcome < 0:
        return None
    return body, tr, dict(bounce=bounce, **c["meta"])


def observe(kind: str, body, tr: Trajectory, rng: np.random.Generator, fps: float | None = None,
            kappa: float | None = None, drop: float = 0.03) -> RawObs:
    """Camera model: projection, silhouette, shading and a CNN-like face-probability read-out with noise."""
    fps = fps or float(rng.choice([30, 60, 120, 240, 480, 960]))
    scale = rng.uniform(600, 2500)
    kappa = kappa if kappa is not None else rng.uniform(1.5, 3.5)
    b0, b1 = rng.uniform(0.3, 0.6), rng.uniform(0.08, 0.25)
    t_end = tr.t[-1]
    ts = np.arange(0.0, t_end, 1.0 / fps)
    if len(ts) < 4:
        ts = np.linspace(0, t_end, 4)
    expo = 0.5 / fps
    n = len(ts)
    x = np.zeros(n); y = np.zeros(n); size = np.zeros(n); asp = np.zeros(n); lum = np.zeros(n)
    probs = np.zeros((n, 3 if kind == "coin" else 7)); qual = np.ones(n)
    cam = CAM_COIN if kind == "coin" else CAM_DICE
    cam_h = 1.6
    for i, t in enumerate(ts):
        p, q, w = tr.at(t)
        R = qrot(q)
        sub = [tr.at(min(t + dt, t_end)) for dt in (0.0, expo / 2, expo)]
        wn = float(np.linalg.norm(w))
        blur = np.tanh(wn * expo * 0.5)
        k = kappa * (1 - 0.8 * blur)
        if kind == "coin":
            ncam = np.mean([abs(qrot(s[1])[:, 2] @ cam) for s in sub])
            nvec = R[:, 2]
            ndc = float(nvec @ cam)
            vis = 1.0 if ndc >= 0 else -1.0
            asp[i] = np.clip(max(ncam, body.thickness / body.size) + rng.normal(0, 0.04), 0.05, 1.0)
            lum[i] = b0 + b1 * vis * nvec[2] + rng.normal(0, 0.03)
            ph = _sigmoid(k * vis + rng.normal(0, 0.5))
            pe = float(np.clip(1 - abs(ndc) / 0.2, 0, 1)) * 0.8
            probs[i] = [ph * (1 - pe), (1 - ph) * (1 - pe), pe]
            x[i] = (p[0] * scale + 640) / FRAME_H
            y[i] = (360 - p[2] * scale) / FRAME_H
            size[i] = body.size * scale / FRAME_H
        else:
            ups = (R @ DIE_FACES.T).T @ cam
            vis = int(np.argmax(ups))
            asp[i] = np.clip(ups[vis] + rng.normal(0, 0.03), 0.3, 1.0)
            lum[i] = b0 + 0.1 * ups[vis] + rng.normal(0, 0.03)
            lg = rng.normal(0, 0.6, 7); lg[vis] += k * 1.5
            lg[6] += 0.3 + 2.5 * blur + 2.0 * max(0, 0.75 - ups[vis])
            e = np.exp(lg - lg.max()); probs[i] = e / e.sum()
            s_eff = scale * cam_h / max(cam_h - p[2], 0.3)
            x[i] = (p[0] * s_eff + 640) / FRAME_H
            y[i] = (360 - p[1] * s_eff) / FRAME_H
            size[i] = body.size * s_eff / FRAME_H
        x[i] += rng.normal(0, 0.5) / FRAME_H
        y[i] += rng.normal(0, 0.5) / FRAME_H
    miss = rng.random(n) < drop
    miss[0] = False
    for i in np.where(miss)[0]:
        x[i], y[i], size[i] = x[i - 1], y[i - 1], size[i - 1]
        qual[i] = 0.0
    return RawObs(ts, x, y, size, asp, lum, qual, probs)


def coin_label(tr: Trajectory) -> int:
    return tr.outcome       # face index 0 = heads, 1 = tails


# --------------------------------------------------------------------------- glyph crops for the FrameCNN
_PIPS = {1: [(0.5, 0.5)], 2: [(0.27, 0.27), (0.73, 0.73)], 3: [(0.27, 0.27), (0.5, 0.5), (0.73, 0.73)],
         4: [(0.27, 0.27), (0.27, 0.73), (0.73, 0.27), (0.73, 0.73)],
         5: [(0.27, 0.27), (0.27, 0.73), (0.5, 0.5), (0.73, 0.27), (0.73, 0.73)],
         6: [(0.27, 0.27), (0.27, 0.5), (0.27, 0.73), (0.73, 0.27), (0.73, 0.5), (0.73, 0.73)]}


def render_crop(kind: str, cls: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Render a 64x64 grey crop of class `cls` (coin: 0 H, 1 T, 2 edge; dice: 0..5 faces, 6 none). Returns (img, aspect)."""
    S = CROP
    img = np.full((S, S), rng.uniform(40, 110), np.uint8)
    fg, ink = rng.uniform(150, 230), rng.uniform(20, 90)
    asp = 1.0
    if kind == "coin":
        asp = rng.uniform(0.35, 1.0) if cls < 2 else rng.uniform(0.07, 0.14)
        r = int(S * rng.uniform(0.30, 0.42))
        tile = np.zeros((S, S), np.uint8)
        cv2.circle(tile, (S // 2, S // 2), r, int(fg), -1)
        if cls < 2:
            cv2.circle(tile, (S // 2, S // 2), int(r * 0.8), int(fg * 0.9), 1)
            cv2.putText(tile, "H" if cls == 0 else "T", (S // 2 - int(r * 0.45), S // 2 + int(r * 0.45)),
                        cv2.FONT_HERSHEY_SIMPLEX, r / 22.0, int(ink), 2, cv2.LINE_AA)
        mask = np.zeros((S, S), np.uint8)
        cv2.circle(mask, (S // 2, S // 2), r, 255, -1)
    else:
        edge = int(S * rng.uniform(0.5, 0.7))
        tile = np.zeros((S, S), np.uint8)
        x0 = (S - edge) // 2
        if cls < 6:
            cv2.rectangle(tile, (x0, x0), (x0 + edge, x0 + edge), int(fg), -1)
            for (px, py) in _PIPS[cls + 1]:
                cv2.circle(tile, (x0 + int(px * edge), x0 + int(py * edge)), max(2, edge // 9), int(ink), -1, cv2.LINE_AA)
            asp = rng.uniform(0.6, 1.0)
        else:
            cv2.rectangle(tile, (x0, x0), (x0 + edge, x0 + edge), int(fg), -1)
            asp = rng.uniform(0.3, 0.6)
            tile = cv2.GaussianBlur(tile, (0, 0), rng.uniform(4, 9))
        mask = np.zeros((S, S), np.uint8)
        cv2.rectangle(mask, (x0, x0), (x0 + edge, x0 + edge), 255, -1)
    ang = rng.uniform(0, 360) if kind == "dice" or cls == 2 else rng.uniform(-25, 25)
    sy = asp if kind == "coin" else 1.0
    M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, 1.0)
    Sq = np.array([[1, 0, 0], [0, sy, S / 2 * (1 - sy)], [0, 0, 1]], np.float32)
    M3 = np.vstack([M, [0, 0, 1]]) @ Sq if kind == "coin" else np.vstack([M, [0, 0, 1]])
    if kind == "coin":
        # squash along the image vertical first, then rotate in-plane
        Rm = np.vstack([cv2.getRotationMatrix2D((S / 2, S / 2), ang, 1.0), [0, 0, 1]])
        M3 = Rm @ Sq
    tile = cv2.warpAffine(tile, M3[:2], (S, S))
    mask = cv2.warpAffine(mask, M3[:2], (S, S))
    out = np.where(mask > 0, tile, img).astype(np.float32)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 2.0))
    out = out * rng.uniform(0.7, 1.2) + rng.normal(0, rng.uniform(2, 10), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8), float(asp)
