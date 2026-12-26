"""Renders a SYNTHETIC coin/dice video from the physics simulator (for tests and for trying the application
without a camera). The clip can be truncated before the end to test early prediction. Not real footage."""
from __future__ import annotations

import cv2
import numpy as np

from .physics.rigid import DIE_FACES, qrot
from .synth import CAM_COIN, CAM_DICE, sample_trial
from .synth import _PIPS


def render_clip(kind: str, path: str, seed: int = 0, fps: float = 240, cut_frac: float = 1.0, bounce: bool | None = None,
                size=(1280, 720)) -> dict:
    rng = np.random.default_rng(seed)
    s = None
    while s is None:
        s = sample_trial(kind, rng, bounce)
    body, tr, meta = s
    zr = float(tr.pos[:, 2].max() - tr.pos[:, 2].min())
    scale = min(2500.0, 560.0 / (zr + 0.1)) if kind == "coin" else 1800.0
    zmin = float(tr.pos[:, 2].min())
    mid = tr.pos[:, :2].mean(0)                                 # keep the whole path inside the frame (dice drift sideways)
    if kind != "coin":
        scale = min(1800.0, 520.0 / max(float(np.ptp(tr.pos[:, :2], axis=0).max()), 0.05))
    W, H = size
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n = int(tr.t[-1] * fps * cut_frac)
    bg = (rng.normal(60, 3, (H, W))).clip(0, 255).astype(np.uint8)
    cam = CAM_COIN if kind == "coin" else CAM_DICE
    for i in range(n):
        p, q, w = tr.at(i / fps)
        R = qrot(q)
        img = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
        if kind == "coin":
            cx, cy = W / 2 + p[0] * scale, H * 0.9 - (p[2] - zmin) * scale
        else:
            cx, cy = W / 2 + (p[0] - mid[0]) * scale, H / 2 - (p[1] - mid[1]) * scale
        if kind == "coin":
            nv = R[:, 2]
            ndc = float(nv @ cam)
            r = body.size * scale / 2
            minor = max(abs(ndc), body.thickness / body.size) * r
            vis = 1 if ndc >= 0 else -1
            g = int(np.clip(150 + 90 * 0.6 * vis * nv[2], 60, 250))
            cv2.ellipse(img, (int(cx), int(cy)), (int(r), max(1, int(minor))), 0, 0, 360, (g, g, g), -1, cv2.LINE_AA)
            if minor > 0.4 * r:
                cv2.putText(img, "H" if vis > 0 else "T", (int(cx - r * 0.35), int(cy + minor * 0.35)), cv2.FONT_HERSHEY_SIMPLEX,
                            r / 22.0, (30, 30, 30), 2, cv2.LINE_AA)
        else:
            ups = (R @ DIE_FACES.T).T @ cam
            vis = int(np.argmax(ups))
            e = body.size * scale * (1.6 / max(1.6 - p[2], 0.3)) / 2
            cv2.rectangle(img, (int(cx - e), int(cy - e)), (int(cx + e), int(cy + e)), (205, 232, 238), -1)
            for (px, py) in _PIPS[vis + 1]:
                cv2.circle(img, (int(cx - e + px * 2 * e), int(cy - e + py * 2 * e)), max(2, int(e / 4.5)), (30, 30, 30), -1, cv2.LINE_AA)
        vw.write(img)
    vw.release()
    return dict(outcome=int(tr.outcome), frames=n, t_end=float(tr.t[-1]), bounce=bool(meta["bounce"]), fps=fps)
