"""Fixed-length kinematic summaries (input of MotionMLP). Same code is used for synthetic and real data."""
from __future__ import annotations

import numpy as np

from ..config import SUMMARY_DIM
from ..features import RawObs
from ..physics.estimators import entropy, estimate_remaining_time, speed_sizes_per_s


def summarize_coin(raw: RawObs, pf: dict, post: dict, bounce: bool) -> np.ndarray:
    v = np.zeros(SUMMARY_DIM, np.float32)
    n = len(raw)
    v[0], v[1], v[2] = n / 100, raw.fps / 500, float(raw.t[-1] - raw.t[0])
    v[3] = float(pf.get("ok", False))
    if pf.get("ok"):
        v[4] = float(np.clip(pf["T_land_mean"] - raw.t[-1], -1, 2))
        v[5] = float(raw.t[-1] > pf["apex_t"])
        v[6] = float(np.clip(pf["T_land_std"], 0, 1))
    v[7] = post.get("omega_map", 0.0) / 350
    v[8] = float(np.clip(post.get("spp", 0.0) / 20, 0, 5))
    v[9] = post.get("p_heads", 0.5) - 0.5
    v[10] = float(np.clip(post.get("ess", 0.0) / 50, 0, 5))
    v[11] = post.get("kappa_map", 0.0)
    v[12], v[13] = float(raw.aspect.mean()), float(raw.aspect.std())
    v[14] = float(raw.quality.mean())
    v[15] = float(bounce)
    return v


def summarize_dice(raw: RawObs, bounce: bool = True) -> np.ndarray:
    v = np.zeros(SUMMARY_DIM, np.float32)
    n = len(raw)
    sp = speed_sizes_per_s(raw)
    rem = estimate_remaining_time(raw)
    probs = raw.probs if raw.probs is not None else np.full((n, 7), 1 / 7)
    last = probs[-3:].mean(0)
    v[0], v[1], v[2] = n / 100, raw.fps / 500, float(raw.t[-1] - raw.t[0])
    v[3] = float(np.clip(np.median(sp[-3:]) / 10, 0, 5))
    v[4], v[5] = rem["rem"], float(rem["decaying"])
    v[6:12] = last[:6] / max(last[:6].sum(), 1e-6)
    v[12] = entropy(probs[-1]) / np.log(7)
    v[13] = float(raw.quality.mean())
    v[14] = float(bounce)
    v[15] = float(last[6])
    return v
