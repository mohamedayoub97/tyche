"""Prediction engine: combines FrameCNN, physics estimators, two temporal networks and the kinematic network.

Rules that keep the output honest:
 * a component that has no trained weights (or insufficient evidence) is EXCLUDED and reported as such, never faked;
 * when the object is already at rest, the visible face is the outcome, so only the frame-level evidence is pooled;
 * the final distribution is a learned log-linear pool + temperature (Guo et al. 2017); disagreement between components
   is reported as mutual information (Lakshminarayanan et al. 2017) and drives the "uncertain" flag.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import BOUNCE_SIGMA, COIN_CLASSES, DICE_CLASSES, FRAME_H, Settings
from .features import RawObs, assemble_features, net_input
from .learn import trainer as tr
from .learn.registry import Registry
from .models import nets
from .models.summary import summarize_coin, summarize_dice
from .vision.coinfaces import get_matcher, probs_from_counts
from .physics.estimators import DiceMarkov, coin_posterior, entropy, estimate_remaining_time, fit_parabola


@dataclass
class Prediction:
    mode: str
    classes: list[str]
    probs: list[float]
    confidence: float
    entropy: float
    disagreement: float
    uncertain: bool
    reasons: list[str]
    components: dict = field(default_factory=dict)      # name -> dict(probs, used, note)
    diagnostics: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    model_versions: dict = field(default_factory=dict)

    @property
    def top(self) -> str:
        return self.classes[int(np.argmax(self.probs))]

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["top"] = self.top
        return d


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


class Engine:
    def __init__(self, registry: Registry, settings: Settings):
        self.reg, self.cfg = registry, settings
        self.device = "cuda" if settings.device == "cuda" and torch.cuda.is_available() else "cpu"
        self.reload()

    # ------------------------------------------------------------------ models
    def reload(self) -> None:
        self.m: dict = {}
        self.versions: dict = {}
        for mode in ("coin", "dice"):
            for kind in ("frame", "gru", "tcn", "motion"):
                name = f"{kind}_{mode}"
                ck = self.reg.load(name)
                if ck is None:
                    continue
                model = nets.build(kind, mode)
                model.load_state_dict(ck["state"])
                model.eval().to(self.device)
                self.m[name] = model
                self.versions[name] = self.reg.active(name)
            st = self.reg.load(f"stack_{mode}")
            if st:
                self.m[f"stack_{mode}"] = st
                self.versions[f"stack_{mode}"] = self.reg.active(f"stack_{mode}")
        mk = self.reg.load("markov_dice")
        self.markov = DiceMarkov.from_dict(mk) if mk else DiceMarkov()
        self.versions["markov_dice"] = self.reg.active("markov_dice") or "prior"

    def has(self, name: str) -> bool:
        return name in self.m

    def status(self) -> dict:
        out = {}
        for n in self.reg.names():
            meta = self.reg.meta(n)
            out[n] = dict(version=self.reg.active(n), trained_on=meta.get("trained_on", "?"))
        return out

    # ------------------------------------------------------------------ frame network
    def face_probs(self, mode: str, crops: np.ndarray) -> np.ndarray | None:
        m = self.m.get(f"frame_{mode}")
        if m is None or len(crops) == 0:
            return None
        return tr.frame_probs(m, crops, self.device)

    def frame_evidence(self, mode: str, crops: np.ndarray, pips: np.ndarray | None = None) -> np.ndarray | None:
        """Per-frame face probabilities: FrameCNN, fused (dice) with classical pip counting measured at full resolution.
        Pip counting needs no training, so it is the main evidence on real dice until the CNN has been fine-tuned on them."""
        cnn = self.face_probs(mode, crops)
        if mode == "coin":
            # the synthetic-glyph CNN says nothing about a real coin: use it only once it has been fine-tuned on real crops
            real = "real" in str(self.reg.meta("frame_coin").get("trained_on", ""))
            return cnn if real else None
        if mode != "dice" or pips is None or not pips.any():
            return cnn
        n = len(pips)
        if cnn is None:
            cnn = np.full((n, 7), 1 / 7)
        out = cnn.copy()
        have = pips.sum(1) > 0
        c6 = cnn[:, :6] / np.maximum(cnn[:, :6].sum(1, keepdims=True), 1e-9)
        z = np.exp(0.35 * np.log(np.clip(c6, 1e-4, 1)) + 0.65 * np.log(np.clip(pips, 1e-4, 1)))
        z = z / z.sum(1, keepdims=True)
        out[have, :6] = z[have] * (1 - cnn[have, 6:7])
        out[:, :6] = np.where(have[:, None], out[:, :6], cnn[:, :6])
        return out

    # ------------------------------------------------------------------ prediction
    def analyze(self, raw: RawObs, mode: str, bounce: bool, rng_seed: int = 0) -> Prediction:
        t0 = time.perf_counter()
        classes = COIN_CLASSES if mode == "coin" else DICE_CLASSES
        K = len(classes)
        comps: dict[str, dict] = {}
        diag: dict = dict(n_frames=len(raw), fps=raw.fps, mean_quality=float(raw.quality.mean()) if len(raw) else 0.0,
                          duration=float(raw.t[-1] - raw.t[0]) if len(raw) else 0.0)
        reasons: list[str] = []
        notes: list[str] = []
        if len(raw) < self.cfg.min_frames:
            return Prediction(mode, classes, [1.0 / K] * K, 1.0 / K, float(np.log(K)), 0.0, True,
                              [f"only {len(raw)} tracked frames (minimum {self.cfg.min_frames})"], {}, diag, [], 0.0, dict(self.versions))
        rem = estimate_remaining_time(raw)
        diag.update(at_rest=rem["at_rest"], remaining_s=rem["rem"], motion_decaying=rem["decaying"])
        if mode == "coin" and self.cfg.coin_view == "above":
            return self._coin_above(raw, rem, diag, t0)
        rng = np.random.default_rng(rng_seed)
        post = dict(p_heads=0.5)
        pf: dict = dict(ok=False)
        p0_dice = None
        # physics-based components
        if mode == "coin":
            ys = self.cfg.surface_y_px / FRAME_H if self.cfg.surface_y_px > 0 else None
            pf = fit_parabola(raw.t, raw.y, raw.quality, ys, rng=rng)
            if pf["ok"]:
                post = coin_posterior(raw, pf["T_land"], BOUNCE_SIGMA if bounce else 0.0, self.cfg.omega_max, self.cfg.light_above)
                comps["physics"] = dict(probs=[post["p_heads"], 1 - post["p_heads"]], used=post["ok"],
                                        note=f"spin {post['omega_map'] / (2 * np.pi):.1f} rev/s, landing in {pf['T_land_mean'] - raw.t[-1]:.2f} s")
                diag.update(omega_rev_s=post["omega_map"] / (2 * np.pi), spp=post["spp"], aliased=post["aliased"], kappa=post["kappa_map"], phi_last=post["phi_last"],
                            scale_px_per_m=pf["scale_px_per_m"], t_land=pf["T_land_mean"], t_land_std=pf["T_land_std"], apex_t=pf["apex_t"],
                            parabola_rms=pf["rms"])
                if post["aliased"]:
                    reasons.append(f"aliasing: only {post['spp']:.1f} frames per rotation half-period (need >= 4); use a higher frame rate")
            else:
                comps["physics"] = dict(probs=None, used=False, note=pf["reason"])
                reasons.append(f"flight not resolved: {pf['reason']}")
        else:
            if raw.probs is not None and self.has("frame_dice"):
                p0 = raw.probs[-3:, :6].mean(0)
                p0_dice = p0 / max(p0.sum(), 1e-9)
                comps["markov"] = dict(probs=self.markov.predict(p0_dice, rem["rem"]).tolist(), used=True,
                                       note=f"{rem['rem']:.2f} s of motion left ({'decaying' if rem['decaying'] else 'not decaying'})")
            else:
                comps["markov"] = dict(probs=None, used=False, note="needs the dice FrameCNN (not trained)")
        # learned components
        feats = assemble_features(raw, mode, bounce)
        x = net_input(feats, mode)
        for kind in ("gru", "tcn"):
            name = f"{kind}_{mode}"
            if self.has(name):
                p, r = tr.predict_prefix(self.m[name], x, self.device)
                comps[kind] = dict(probs=p.tolist(), used=True, note=f"time-to-rest {r:.2f} s")
            else:
                comps[kind] = dict(probs=None, used=False, note="no trained weights")
        if self.has(f"motion_{mode}"):
            s = summarize_coin(raw, pf, post, bounce) if mode == "coin" else summarize_dice(raw, bounce)
            p = tr.summary_probs(self.m[f"motion_{mode}"], s[None], self.device)[0]
            comps["motion"] = dict(probs=p.tolist(), used=True, note="kinematic summary")
        else:
            comps["motion"] = dict(probs=None, used=False, note="no trained weights")
        # frame-level evidence when the object is at rest
        frame_p = None
        if rem["at_rest"] and raw.probs is not None:
            fp = raw.probs[-3:].mean(0)
            if mode == "coin":
                s = fp[0] + fp[1]
                if s > 0.5:
                    frame_p = np.array([fp[0], fp[1]]) / s
            else:
                s = fp[:6].sum()
                if s > 0.5:
                    frame_p = fp[:6] / s
        if frame_p is not None:
            comps["frame"] = dict(probs=frame_p.tolist(), used=True, note="object at rest: visible face is the outcome")
        probs, used = self._pool(mode, comps, frame_p is not None)
        if probs is None:
            probs = np.full(K, 1.0 / K)
            reasons.append("no usable trained or physical component for this clip")
        conf, ent = float(probs.max()), entropy(probs)
        mi = 0.0
        arrs = [np.array(comps[c]["probs"]) for c in used]
        if len(arrs) >= 2:
            mi = max(entropy(np.mean(arrs, 0)) - float(np.mean([entropy(a) for a in arrs])), 0.0)
        if diag["mean_quality"] < self.cfg.min_quality:
            reasons.append(f"tracking quality {diag['mean_quality']:.2f} is below {self.cfg.min_quality:.2f}")
        if conf < self.cfg.conf_threshold:
            reasons.append(f"confidence {conf:.2f} is below the {self.cfg.conf_threshold:.2f} threshold")
        if mi > self.cfg.disagreement_threshold:
            reasons.append(f"components disagree (mutual information {mi:.2f} nats)")
        if not any(self.reg.meta(n).get("trained_on") and "real" in str(self.reg.meta(n).get("trained_on")) for n in self.reg.names()):
            notes.append("Networks are pre-trained on simulated physics only and have not been validated on real footage.")
        diag["components_used"] = used
        return Prediction(mode, classes, probs.tolist(), conf, ent, mi, bool(reasons), reasons, _jsonable(comps), _jsonable(diag), notes,
                          (time.perf_counter() - t0) * 1000, dict(self.versions))

    def _coin_above(self, raw: RawObs, rem: dict, diag: dict, t0: float) -> Prediction:
        """Hand-held / top-down coin: the spin cannot be resolved, so only the face lying up once the coin has settled is read,
        by matching it to the enrolled heads/tails references (see vision.coinfaces). Nothing is guessed when it is unreadable."""
        classes, reasons, comps = COIN_CLASSES, [], {}
        for k in ("physics", "gru", "tcn", "motion"):
            comps[k] = dict(probs=None, used=False, note="assumes a side-on view (camera set to 'from above')")
        nh = nt = n_ev = 0
        if raw.pips is not None and raw.pips.shape[1] == 2:
            win = raw.pips[-90:]
            nh, nt = int(win[:, 0].sum()), int(win[:, 1].sum())
            n_ev = int((win.sum(1) > 0).sum())
        diag.update(match_heads=nh, match_tails=nt, frames_with_match=n_ev)
        probs = np.array([0.5, 0.5])
        decided = False
        strong = nh + nt >= 40 and max(nh, nt) >= 3 * max(min(nh, nt), 1) and n_ev >= 6      # camera zoom/shake can hide "rest"
        if not get_matcher().ready:
            reasons.append("no reference faces enrolled for this coin (Settings > enrol heads and tails)")
        elif not rem["at_rest"] and not strong:
            reasons.append(f"the coin has not clearly settled and no face is readable (matches heads {nh}, tails {nt})")
        else:
            p = probs_from_counts(nh, nt, 12)
            if p is None or max(nh, nt) < 2 * max(min(nh, nt), 1) or n_ev < 2:
                reasons.append(f"resting face unreadable (matches heads {nh}, tails {nt}; the coin is too small or blurred in this clip)")
            else:
                probs = np.clip(p, 0.03, 0.97); decided = True
                comps["frame"] = dict(probs=probs.tolist(), used=True, note=f"resting face matched: heads {nh} / tails {nt} inliers over {n_ev} frames")
        conf = float(probs.max())
        return Prediction("coin", classes, probs.tolist(), conf, entropy(probs), 0.0, not decided, reasons, _jsonable(comps),
                          _jsonable(dict(diag, components_used=["frame"] if decided else [])),
                          ["Hand-held top view: the flip itself is not analysed, only the face that ends up facing the camera."],
                          (time.perf_counter() - t0) * 1000, dict(self.versions))

    def _pool(self, mode: str, comps: dict, at_rest_evidence: bool):
        if at_rest_evidence:
            return np.array(comps["frame"]["probs"]), ["frame"]
        avail = [c for c, v in comps.items() if v["probs"] is not None and c != "frame"]
        if not avail:
            return None, []
        st = self.m.get(f"stack_{mode}")
        logp = np.log(np.clip(np.array([comps[c]["probs"] for c in avail]), 1e-6, 1))
        if st:
            names = st["components"]
            lw = np.array(st["logit_w"])
            w = np.array([np.exp(lw[names.index(c)]) if c in names else np.exp(lw).mean() for c in avail])
            T = float(np.exp(st["log_t"][0]))
        else:
            w, T = np.ones(len(avail)), 1.0
        w = w / w.sum()
        z = (w[:, None] * logp).sum(0) / T
        p = np.exp(z - z.max())
        return p / p.sum(), avail

    def evolution(self, raw: RawObs, mode: str, bounce: bool, max_points: int = 10) -> list[dict]:
        """Prediction after each prefix of the clip (reproduces what the user would have seen frame by frame)."""
        n = len(raw)
        lo = min(self.cfg.min_frames, n)
        ks = sorted(set(np.linspace(lo, n, min(max_points, n - lo + 1)).astype(int).tolist()))
        out = []
        for k in ks:
            p = self.analyze(raw.prefix(k), mode, bounce)
            out.append(dict(n=int(k), t=float(raw.t[k - 1]), probs=p.probs, confidence=p.confidence, uncertain=p.uncertain))
        return out
