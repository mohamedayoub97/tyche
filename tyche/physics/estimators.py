"""Physics-based estimators that turn tracked measurements into outcome probabilities.

Coin (silhouette + shading model)
---------------------------------
A flipped coin spins about a roughly horizontal axis a = (cos al, sin al, 0) (z up, camera on the y axis).
Starting flat with face A up, the coin normal is
    n(t) = (sin phi sin al, -sin phi cos al, cos phi),   phi(t) = phi0 + omega t        (Keller 1986; Diaconis et al. 2007)
With kappa = |cos al| (unknown, the projection of the spin axis on the camera axis):
 * silhouette: minor/major axis of the projected disc a(t) = max(kappa |sin phi|, h/D)    (h/D = thickness ratio)
 * visible face: A is visible iff sin phi < 0
 * shading under an overhead light: B(t) = b0 + b1 s(t) cos phi(t), b1 >= 0, s = +1 if A is the visible face.
   The silhouette alone cannot separate phi from -phi (spin direction); the shading term breaks that symmetry.
 * landing: face A is up iff cos(phi(T)) > 0 for a coin caught in the hand (Keller's no-bounce limit). Every bounce adds
   phase noise (Strzalko et al. 2008; 2010), modelled as N(0, sigma_b^2).
The posterior over (omega, phi0, kappa, face identity) is evaluated on a lattice (Bayes' rule, Gaussian likelihoods,
coarse-to-fine), so aliasing (too few frames per rotation) or a spin axis pointing at the camera (kappa ~ 0) gives a
multi-modal/flat posterior and p ~ 0.5 instead of a false confident answer. The landing time T comes from the parabola fit.

Ballistic fit:  y(t) = c0 + c1 t + c2 t^2 with c2 = g_px / 2, so the px/m scale is self-calibrated from gravity,
 scale = 2 c2 / g  (Strzalko 2010 ch. 4; Bar-Shalom 2001 ch. 5 for the least-squares covariance).

Dice (Markov tumble model)
--------------------------
Let p be the distribution of the upward face and M the face-transition operator of one remaining tumble:
    M = p_stay I + (p_adj / 4) A + p_opp O      (A: adjacency of faces, O: opposite-face permutation)
    p_final = sum_n Poisson(n; lambda) p M^n,   lambda = remaining_time / tau
Dissipative bounces make the die more likely to keep or slightly change its upper face than to be fully randomised
(Nagler & Richter 2008; Kapitaniak et al. 2012; Dimitriadis et al. 2016). p_stay, p_opp and tau are priors that
`fit_markov` re-estimates by maximum likelihood from confirmed real trials.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import G, FRAME_H
from ..features import RawObs, speed_sizes_per_s
from .rigid import DIE_FACES


# --------------------------------------------------------------------------- ballistic fit
def fit_parabola(t: np.ndarray, y: np.ndarray, q: np.ndarray, y_surface: float | None, n_samples: int = 24,
                 rng: np.random.Generator | None = None) -> dict:
    """Weighted quadratic fit of the vertical image coordinate (normalised by FRAME_H). Returns landing-time samples."""
    out = dict(ok=False, reason="not enough tracked frames")
    m = q > 0.3
    if m.sum() < 6:
        return out
    t, y, q = t[m], y[m], q[m]
    i_low = int(np.argmax(y))                       # lowest point reached = ground contact / catch
    if i_low >= 6:
        t, y, q = t[: i_low + 1], y[: i_low + 1], q[: i_low + 1]
    try:
        coef, cov = np.polyfit(t - t[0], y, 2, w=np.sqrt(q), cov="unscaled")
    except (np.linalg.LinAlgError, ValueError):
        return out
    c2, c1, c0 = coef
    if c2 <= 0:
        out["reason"] = "no downward curvature (object not in free flight)"
        return out
    resid = y - np.polyval(coef, t - t[0])
    s2 = float(np.sum(q * resid ** 2) / max(len(t) - 3, 1))
    cov = cov * max(s2, 1e-10)
    scale_px_per_m = 2 * c2 * FRAME_H / G
    y_s = y_surface if y_surface is not None else float(np.polyval(coef, 0.0))
    rng = rng or np.random.default_rng(0)
    smp = rng.multivariate_normal(coef, cov, size=n_samples)
    T = []
    for a, b, c in smp:
        if a <= 0:
            continue
        disc = b * b - 4 * a * (c - y_s)
        if disc > 0:
            T.append(t[0] + (-b + np.sqrt(disc)) / (2 * a))
    if len(T) < 3:
        out["reason"] = "landing height is never reached by the fitted parabola"
        return out
    apex = t[0] - c1 / (2 * c2)
    return dict(ok=True, reason="", coef=coef, c2=c2, scale_px_per_m=scale_px_per_m, apex_t=apex,
                T_land=np.asarray(T), T_land_mean=float(np.mean(T)), T_land_std=float(np.std(T)), t0=t[0], rms=float(np.sqrt(s2)))


# --------------------------------------------------------------------------- coin posterior
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(9)
_GH_W = _GH_W / _GH_W.sum()
# Parameter lattice (all grids are subsets of it so refined points can be de-duplicated exactly).
D_OM, D_PH, D_KA = 0.5, 2 * np.pi / 180, 0.05
PHASE_MODEL_SIGMA = 0.3      # rad, unmodelled precession/wobble and tracking bias (Diaconis 2007 reports wobble angles up to ~0.25 rad)
S_OM, S_PH, S_KA = 8, 5, 3                  # coarse-grid strides in lattice units


def _loglik(ioms, iphs, ikas, tau, a, lz, w, ph, thick, sig_a, sig_b, light_above, chunk=4000):
    """Log-likelihood at lattice points (vectorised over points and frames).
    Model (spin about a horizontal axis whose projection on the camera axis is kappa = |cos alpha|):
        n = (sin phi sin a, -sin phi cos a, cos phi),  n.c = -kappa sin phi,  A up  <=>  cos phi(T) > 0.
        aspect = max(kappa |sin phi|, h/D);  visible face A iff sin phi < 0;  B = b0 + b1 s cos phi,  b1 >= 0."""
    n = len(ioms)
    out1 = np.empty(n); out2 = np.empty(n)
    wsum = w.sum()
    lzb = np.sum(w * lz) / wsum
    sbb = float(np.sum(w * (lz - lzb) ** 2))
    for s0 in range(0, n, chunk):
        sl = slice(s0, s0 + chunk)
        om = ioms[sl] * D_OM
        p0 = iphs[sl] * D_PH
        ka = ikas[sl] * D_KA
        phi = p0[:, None] + om[:, None] * tau[None, :]
        sn, cs = np.sin(phi), np.cos(phi)
        sg = np.where(sn <= 0, 1.0, -1.0)            # +1 when face A is the visible one
        ll = -np.sum(w * (a - np.maximum(ka[:, None] * np.abs(sn), thick)) ** 2, 1) / (2 * sig_a ** 2)
        if light_above:
            u = sg * cs
            ub = np.sum(w * u, 1, keepdims=True) / wsum
            suu = np.sum(w * (u - ub) ** 2, 1)
            sub = np.sum(w * (u - ub) * (lz - lzb), 1)
            b1 = np.clip(sub / (suu + 1e-9), 0, None)
            ll = ll - (sbb - 2 * b1 * sub + b1 ** 2 * suu) / (2 * sig_b ** 2)
        lp, lq = np.log(ph), np.log(1 - ph)
        out1[sl] = ll + np.sum(w * np.where(sg > 0, lp, lq), 1)     # hypothesis: face A is heads
        out2[sl] = ll + np.sum(w * np.where(sg > 0, lq, lp), 1)     # hypothesis: face A is tails
    return out1, out2


def coin_posterior(raw: RawObs, T_samples: np.ndarray, bounce_sigma: float, omega_max: float = 350.0,
                   light_above: bool = True, thick: float = 0.07, sig_a: float = 0.15, sig_b: float = 1.0,
                   max_frames: int = 48, n_modes: int = 40, temper: float = 0.3) -> dict:
    """Coarse-to-fine Bayesian grid posterior of P(heads up) from silhouette, shading and CNN face evidence."""
    m = raw.quality > 0.3
    if m.sum() < 4 or len(T_samples) == 0:
        return dict(p_heads=0.5, ok=False, reason="insufficient evidence", omega_map=0.0, ess=0.0, spp=0.0, aliased=True,
                    kappa_map=0.0, fps=raw.fps, n_used=int(m.sum()), omega_std=0.0)
    t = raw.t[m]; a = raw.aspect[m]; lum = raw.lum[m]; qw = raw.quality[m]
    probs = raw.probs[m] if raw.probs is not None else np.full((m.sum(), 3), 1 / 3)
    ph = np.clip(probs[:, 0] / np.maximum(probs[:, 0] + probs[:, 1], 1e-6), 0.02, 0.98)
    ph = np.where(probs[:, 2] > 0.5, 0.5, ph)                     # edge-on frames carry no face information
    fps = 1.0 / max(float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30, 1e-6)
    stride = max(1, int((fps * np.pi / omega_max) // 4))           # keep >= 4 samples per |cos| period at omega_max
    idx = np.arange(len(t) - 1, -1, -stride)[:max_frames][::-1]
    t, a, lum, qw, ph = t[idx], a[idx], lum[idx], qw[idx], ph[idx]
    tau = t - t[0]
    Tp = np.asarray(T_samples) - t[0]
    lz = (lum - lum.mean()) / max(float(lum.std()), 0.02)
    w = qw / qw.sum() * len(qw)
    kw = dict(tau=tau, a=a, lz=lz, w=w, ph=ph, thick=thick, sig_a=sig_a, sig_b=sig_b, light_above=light_above)
    n_om = int(omega_max / D_OM)
    co = np.arange(-n_om, n_om + 1, S_OM); cp = np.arange(0, 180, S_PH); ck = np.arange(S_KA, 21, S_KA)
    G_o, G_p, G_k = np.meshgrid(co, cp, ck, indexing="ij")
    io, ip, ik = G_o.ravel(), G_p.ravel(), G_k.ravel()
    l1, l2 = _loglik(io, ip, ik, **kw)
    lc = np.logaddexp(l1, l2)
    top = np.argsort(lc)[::-1][:n_modes]
    do, dp, dk = np.meshgrid(np.arange(-S_OM, S_OM + 1), np.arange(-S_PH, S_PH + 1), np.arange(-S_KA, S_KA + 1), indexing="ij")
    do, dp, dk = do.ravel(), dp.ravel(), dk.ravel()
    fo = (io[top][:, None] + do[None]).ravel(); fp = ((ip[top][:, None] + dp[None]) % 180).ravel()
    fk = np.clip(ik[top][:, None] + dk[None], 1, 20).ravel(); fo = np.clip(fo, -n_om, n_om)
    key = (fo + n_om) * 180 * 21 + fp * 21 + fk
    _, u = np.unique(key, return_index=True)
    fo, fp, fk = fo[u], fp[u], fk[u]
    l1, l2 = _loglik(fo, fp, fk, **kw)
    prior = -0.5 * np.log(1.02 - (fk * D_KA) ** 2)                    # alpha uniform on the circle -> p(kappa)
    l1, l2 = temper * l1 + prior, temper * l2 + prior       # tempered likelihood: frame errors are correlated, so the
    # raw product of per-frame Gaussians is over-confident (power-posterior / robust Bayes)
    mx = max(l1.max(), l2.max())
    w1, w2 = np.exp(l1 - mx), np.exp(l2 - mx)
    z = w1.sum() + w2.sum(); w1 /= z; w2 /= z
    tot = w1 + w2
    om_v = fo * D_OM
    phT = fp[:, None] * D_PH + om_v[:, None] * Tp[None, :]
    bounce_sigma = float(np.hypot(bounce_sigma, PHASE_MODEL_SIGMA))
    if bounce_sigma > 1e-6:
        pa = np.sum(_GH_W * (np.cos(phT[..., None] + bounce_sigma * _GH_X) > 0), -1)
    else:
        pa = (np.cos(phT) > 0).astype(float)
    pa = pa.mean(1)
    p_heads = float(np.sum(w1 * pa + w2 * (1 - pa)))
    j = int(np.argmax(tot))
    mean_om = float(np.sum(tot * om_v))
    omap = float(om_v[j])
    phi_last = float(fp[j] * D_PH + om_v[j] * tau[-1])
    spp = fps * np.pi / max(abs(omap), 1.0)
    return dict(p_heads=p_heads, ok=True, reason="", omega_map=omap, phi_last=phi_last, kappa_map=float(fk[j] * D_KA), ess=float(1.0 / np.sum(tot ** 2)),
                spp=float(spp), aliased=bool(spp < 4.0), fps=float(fps), n_used=int(len(t)),
                omega_std=float(np.sqrt(np.sum(tot * (om_v - mean_om) ** 2))))


# --------------------------------------------------------------------------- rest / remaining time
def estimate_remaining_time(raw: RawObs, v_rest: float = 0.2, window_s: float = 0.35) -> dict:
    """Fit log-speed decay over the latest window; remaining = tau ln(v_now / v_rest)."""
    v = speed_sizes_per_s(raw)
    m = raw.quality > 0.3
    if m.sum() < 5:
        return dict(rem=1.0, at_rest=False, decaying=False)
    t, v = raw.t[m], v[m]
    k = np.where(t >= t[-1] - window_s)[0]
    if len(k) < 4:
        k = np.arange(max(0, len(t) - 4), len(t))
    vn = float(np.median(v[-3:]))
    at_rest = bool(np.median(v[-4:]) < v_rest * 3 and v[-3:].max() < 1.5)      # robust to a single jittery frame
    if at_rest:
        return dict(rem=0.0, at_rest=True, decaying=True, v_now=vn)
    sl = np.polyfit(t[k] - t[k][0], np.log(v[k] + 1e-3), 1)[0]
    if sl < -0.5:
        tau = -1.0 / sl
        return dict(rem=float(np.clip(tau * np.log(max(vn, v_rest) / v_rest), 0.0, 3.0)), at_rest=False, decaying=True, v_now=vn)
    return dict(rem=1.0, at_rest=False, decaying=False, v_now=vn)


# --------------------------------------------------------------------------- dice Markov model
def _face_structure():
    n = DIE_FACES
    adj = np.zeros((6, 6)); opp = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            d = float(n[i] @ n[j])
            if abs(d) < 1e-9:
                adj[i, j] = 1
            elif d < -0.5:
                opp[i, j] = 1
    return adj, opp


@dataclass
class DiceMarkov:
    p_stay: float = 0.35
    p_opp: float = 0.10
    tau: float = 0.12
    adj: np.ndarray = field(default_factory=lambda: _face_structure()[0], repr=False)
    opp: np.ndarray = field(default_factory=lambda: _face_structure()[1], repr=False)

    def matrix(self) -> np.ndarray:
        p_adj = 1.0 - self.p_stay - self.p_opp
        return self.p_stay * np.eye(6) + p_adj / 4.0 * self.adj + self.p_opp * self.opp

    def predict(self, p0: np.ndarray, remaining: float, n_max: int = 30) -> np.ndarray:
        lam = float(np.clip(remaining / self.tau, 0.0, 12.0))
        M = self.matrix()
        out, cur = np.zeros(6), np.asarray(p0, float).copy()
        logp = -lam
        for n in range(n_max):
            wn = np.exp(logp)
            out += wn * cur
            cur = cur @ M
            logp += np.log(max(lam, 1e-12)) - np.log(n + 1)
        return out / out.sum()

    def to_dict(self) -> dict:
        return dict(p_stay=self.p_stay, p_opp=self.p_opp, tau=self.tau)

    @classmethod
    def from_dict(cls, d: dict) -> "DiceMarkov":
        return cls(float(d["p_stay"]), float(d["p_opp"]), float(d["tau"]))


def fit_markov(samples: list[tuple[np.ndarray, float, int]]) -> tuple[DiceMarkov, float]:
    """Maximum-likelihood grid fit of (p_stay, p_opp, tau) from (p_cut, remaining_time, final_face) triples."""
    best, best_ll = DiceMarkov(), -np.inf
    for ps in np.arange(0.05, 0.86, 0.1):
        for po in (0.0, 0.05, 0.1, 0.2, 0.3):
            if ps + po >= 0.98:
                continue
            for tau in (0.05, 0.08, 0.12, 0.2, 0.35):
                mk = DiceMarkov(ps, po, tau)
                ll = sum(np.log(max(mk.predict(p, r)[y], 1e-6)) for p, r, y in samples)
                if ll > best_ll:
                    best, best_ll = mk, ll
    return best, float(best_ll / max(len(samples), 1))


def entropy(p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, float), 1e-12, 1)
    return float(-(p * np.log(p)).sum())
