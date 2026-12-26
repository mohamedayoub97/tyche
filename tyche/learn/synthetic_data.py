"""Builds SYNTHETIC training sets from the physics simulator. Never mixed into real-data metrics."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from ..config import BOUNCE_SIGMA
from ..features import RawObs, assemble_features, decim_idx, net_input
from ..models.summary import summarize_coin, summarize_dice
from ..physics.estimators import coin_posterior, fit_parabola
from ..synth import observe, render_crop, sample_trial


def make_sequences(kind: str, n: int, seed: int, log: Callable[[str], None] = print) -> list[dict]:
    rng = np.random.default_rng(seed)
    out, t0 = [], time.time()
    while len(out) < n:
        s = sample_trial(kind, rng)
        if s is None:
            continue
        body, tr, meta = s
        fps = float(rng.choice([30, 60, 120, 240, 480]))
        raw = observe(kind, body, tr, rng, fps=fps)
        out.append(dict(raw=raw, y=int(tr.outcome), bounce=bool(meta["bounce"]), t_end=float(tr.t[-1]),
                        rest=np.clip(tr.t[-1] - raw.t, 0, 3).astype(np.float32)))
        if len(out) % 50 == 0:
            log(f"  simulated {len(out)}/{n} {kind} trials ({time.time() - t0:.0f}s)")
    return out


def to_seq_data(trials: list[dict], mode: str) -> list[dict]:
    return [dict(x=net_input(assemble_features(t["raw"], mode, t["bounce"]), mode), y=t["y"], rest=t["rest"][decim_idx(len(t["rest"]))]) for t in trials]


def summary_at(raw: RawObs, mode: str, bounce: bool, settings_surface_y=None, rng=None) -> np.ndarray:
    if mode == "coin":
        pf = fit_parabola(raw.t, raw.y, raw.quality, settings_surface_y, rng=rng)
        post = coin_posterior(raw, pf["T_land"], BOUNCE_SIGMA if bounce else 0.0) if pf.get("ok") else dict(p_heads=0.5)
        return summarize_coin(raw, pf, post, bounce)
    return summarize_dice(raw, bounce)


def to_summary_data(trials: list[dict], mode: str, cuts: int, seed: int, log: Callable[[str], None] = print) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i, t in enumerate(trials):
        raw: RawObs = t["raw"]
        n = len(raw)
        lo = max(8, int(0.25 * n))
        for c in rng.integers(lo, n + 1, size=cuts):
            r = raw.prefix(int(c))
            out.append(dict(x=summary_at(r, mode, t["bounce"], rng=rng), y=t["y"], rest=float(max(t["t_end"] - r.t[-1], 0.0))))
        if (i + 1) % 100 == 0:
            log(f"  summarised {i + 1}/{len(trials)} {mode} trials")
    return out


def frame_batch_fn(mode: str):
    k = 3 if mode == "coin" else 7
    kind = "coin" if mode == "coin" else "dice"

    def make(bs: int, rng: np.random.Generator):
        ys = rng.integers(0, k, bs)
        if mode == "coin":
            ys = np.where(rng.random(bs) < 0.1, 2, rng.integers(0, 2, bs))
        xs, asp = [], []
        for y in ys:
            im, a = render_crop(kind, int(y), rng)
            xs.append(im); asp.append(a)
        return np.stack(xs), ys.astype(np.int64), np.array(asp, np.float32)
    return make
