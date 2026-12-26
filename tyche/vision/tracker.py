"""Object detection and tracking, robust to a hand-held camera.

Dice (default colour path): the die's own appearance is learned from the first frame where an ivory-coloured compact blob is found
  (hue/saturation histogram, back-projection, cv2.calcBackProject) -- this does not need a static background, so it works with a phone
  held in the hand. Candidates are scored by size consistency, compactness and distance to the Kalman prediction.
Coins / static scenes: Gaussian-mixture background subtraction (Zivkovic 2004) with a frame-difference fallback.
Both: constant-velocity Kalman filter (Kalman 1960; Bar-Shalom et al. 2001) for gating and bridging dropped frames, and
  global camera-motion compensation by phase correlation of the background, so image-plane speeds and rest detection are not
  corrupted by camera shake. Pips of a resting die are counted at full resolution (count_pips).
Measurements: centroid, major-axis size, silhouette aspect sqrt(lambda_min/lambda_max), mean luminance, a 64x64 crop, sharpness.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import CROP
from ..features import RawObs



@dataclass
class FrameObs:
    t: float
    found: bool
    cx: float = 0.0             # raw pixel coordinates (for overlays)
    cy: float = 0.0
    sx: float = 0.0             # camera-motion compensated coordinates (for dynamics)
    sy: float = 0.0
    size: float = 0.0           # px, major-axis diameter (original resolution)
    aspect: float = 1.0
    lum: float = 0.0
    quality: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    sharp: float = 0.0
    crop: np.ndarray | None = None
    pips: np.ndarray | None = None      # (6,) probabilities of the visible face from pip counting, None if unusable
    H: float = 720.0
    contour: np.ndarray | None = None


class Kalman2D:
    def __init__(self, q: float = 4.0e3, r: float = 2.0):
        self.q, self.r, self.x, self.P = q, r, None, np.eye(4) * 1e3

    def init(self, px, py):
        self.x = np.array([px, py, 0.0, 0.0]); self.P = np.diag([4.0, 4.0, 1e5, 1e5])

    def predict(self, dt: float):
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * self.q
        return self.x[:2].copy()

    def update(self, z):
        H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
        S = H @ self.P @ H.T + np.eye(2) * self.r
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P


def count_pips(bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray | None, int, float]:
    """Count dark pips on the visible die face. Returns (probabilities over faces 1..6 or None, count, confidence)."""
    h, w = mask.shape
    side = float(np.sqrt(max(mask.sum() / 255.0, 1.0)))
    if side < 22:
        return None, 0, 0.0
    if side < 70:                                        # upsample small dice so that pips span several pixels
        f = 70.0 / side
        bgr = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC); mask = cv2.resize(mask, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
        side *= f
    v = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2], (3, 3), 0)
    k = max(3, int(side * 0.14))
    face = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if face.sum() < 50 * 255:
        return None, 0, 0.0
    ref = float(np.percentile(v[face > 0], 70))
    dark = ((v < 0.66 * ref) & (face > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
    area_face = float((face > 0).sum())
    areas = [st[i, cv2.CC_STAT_AREA] for i in range(1, n) if 0.004 * area_face < st[i, cv2.CC_STAT_AREA] < 0.12 * area_face]
    cnt = len(areas)
    if cnt < 1 or cnt > 6:
        return None, cnt, 0.0
    regular = 1.0 - min(float(np.std(areas) / max(np.mean(areas), 1)), 1.0) * 0.6
    sharp = float(cv2.Laplacian(v, cv2.CV_64F).var())
    conf = float(np.clip(0.25 + 0.55 * regular + (0.15 if sharp > 40 else 0.0), 0.2, 0.9))
    p = np.full(6, (1 - conf) / 5.0); p[cnt - 1] = conf
    return p, cnt, conf


class Tracker:
    def __init__(self, roi: tuple[int, int, int, int] | None = None, mode: str = "coin", work_side: int = 960, coin_exclude: str | None = None):
        self.roi, self.mode, self.work_side, self.coin_exclude = roi, mode, work_side, coin_exclude
        self.reset()

    def reset(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=90, varThreshold=28, detectShadows=False)
        self.kf = Kalman2D(); self.last_t = None; self.last = None; self.n = 0; self.prev_diff = None
        self.lab_lo = self.lab_hi = None; self.area_ref = None; self.cum = np.zeros(2); self.prev_stab = None; self.win = None; self.miss = 0

    def set_roi(self, roi):
        self.roi = roi

    # ------------------------------------------------------------------ helpers
    def _stabilise(self, gray_small: np.ndarray, s: float):
        g = cv2.resize(gray_small, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.prev_stab is not None and self.prev_stab.shape == g.shape:
            if self.win is None or self.win.shape != g.shape[::-1] and self.win.shape != g.shape:
                self.win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(self.prev_stab, g, self.win)
            if resp > 0.05 and abs(dx) < 80 and abs(dy) < 80:
                self.cum += np.array([dx, dy]) * 2.0 / s          # to original-resolution pixels
        self.prev_stab = g

    def _bootstrap(self, small: np.ndarray, small_area: float, kind: str = "dice") -> bool:
        """Learn the die's CIE-Lab colour range from the first bright, greenish-white, compact blob that contains dark pips.
        (Ivory dice have a* just below neutral while skin and wood have a* well above it, so a* separates them even when hue is unreliable.)"""
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)
        if kind == "coin":      # gold coin: b* far above skin (~139) and cloth (~128), a* below skin (~148)
            m = cv2.inRange(lab, (90, 112, 146), (250, 142, 210))
        else:
            m = cv2.inRange(lab, (185, 100, 112), (255, 128, 150))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, bs = None, 0.0
        for c in cnts:
            a = cv2.contourArea(c)
            if not (0.00008 * small_area < a < (0.15 if kind == "coin" else 0.02) * small_area):
                continue
            x, y, w, h = cv2.boundingRect(c)
            fill, ar = a / max(w * h, 1), max(w, h) / max(min(w, h), 1)
            if fill < (0.65 if kind == "coin" else 0.55) or ar > (1.5 if kind == "coin" else 1.9):
                continue
            sc = a * fill
            if sc > bs:
                best, bs = c, sc
        if best is None:
            return False
        mask = np.zeros(m.shape, np.uint8); cv2.drawContours(mask, [best], -1, 255, -1)
        px = lab[mask > 0]
        px = px[px[:, 0] > np.percentile(px[:, 0], 40)]                # drop pips / shaded edge pixels
        lo = np.percentile(px, 3, axis=0) - np.array([55, 4, 3]); hi = np.percentile(px, 97, axis=0) + np.array([40, 4, 10])
        # white balance drifts during a clip (die b* went 131 -> 149): open the yellow side of b*, keep a* tight (skin/wood a* > 130)
        if kind == "coin":
            self.lab_lo = (int(max(lo[0] - 10, 60)), int(max(lo[1], 112)), int(max(lo[2], 143)))
            self.lab_hi = (255, int(min(hi[1] + 4, 142)), 215)
        else:
            self.lab_lo = (int(lo[0]), int(lo[1]), int(lo[2] + 3))
            self.lab_hi = (255, int(min(hi[1], 129)), 175)
        self.area_ref = cv2.contourArea(best)
        return True

    def _candidates_colour(self, small, region_mask):
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)
        m = cv2.inRange(lab, self.lab_lo, self.lab_hi)
        if region_mask is not None:
            m = cv2.bitwise_and(m, region_mask)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))     # closes the holes left by pips
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # ------------------------------------------------------------------ main
    def process(self, frame_bgr: np.ndarray, t: float) -> FrameObs:
        H0, W0 = frame_bgr.shape[:2]
        s = min(1.0, self.work_side / max(H0, W0))
        small = cv2.resize(frame_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame_bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self._stabilise(gray, s)
        hh, ww = gray.shape
        region = None
        if self.roi is not None:
            x, y, w, h = (int(v * s) for v in self.roi)
            region = np.zeros((hh, ww), np.uint8); region[y:y + h, x:x + w] = 255
        warm = self.n == 0
        self.n += 1
        dt = 0.0 if self.last_t is None else max(t - self.last_t, 1e-4)
        pred = self.kf.predict(dt) if self.kf.x is not None and dt > 0 else None
        colour = self.mode == "dice"
        if self.mode == "coin" and self.lab_lo is None and self.n <= 60:
            self._bootstrap(small, float(hh * ww), "coin")          # hand-held phone: learn the gold colour instead of a background
        colour = colour or (self.mode == "coin" and self.lab_lo is not None)
        if colour:
            if self.lab_lo is None:
                self._bootstrap(small, float(hh * ww))
            fg = self._candidates_colour(small, region) if self.lab_lo is not None else np.zeros((hh, ww), np.uint8)
            min_a, max_a = 25.0, (0.02 if self.mode == "dice" else 0.25) * hh * ww
        else:
            g = cv2.GaussianBlur(gray, (3, 3), 0)
            fg = self.bg.apply(g, learningRate=0.002 if self.n > 5 else -1)
            if self.prev_diff is not None and (fg > 127).sum() < 9:
                fg = ((cv2.absdiff(g, self.prev_diff) > 12).astype(np.uint8)) * 255
            self.prev_diff = g
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            if region is not None:
                fg = cv2.bitwise_and(fg, region)
            min_a, max_a = 9.0, 0.12 * hh * ww
        cnts = [] if warm and not colour else cv2.findContours((fg > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        best, best_score = None, 0.0
        gate = max(0.18 * max(hh, ww), 60.0) if self.miss < 6 else 1e9
        for c in cnts:
            a = cv2.contourArea(c)
            if a < min_a or a > max_a:
                continue
            x, y, w, h = cv2.boundingRect(c)
            fill = a / max(w * h, 1)
            ar = max(w, h) / max(min(w, h), 1)
            score = a * fill / (1.0 + max(ar - 1.4, 0.0))
            if colour:
                if fill < 0.5 or ar > (2.4 if self.mode == "dice" else 1.9):
                    continue
                ref = self.area_ref
                if ref:
                    ratio = a / ref
                    score *= 1.0 if (0.3 < ratio < 4.0 or self.mode == "coin" and 0.02 < ratio < 60) else 0.15
            if pred is not None:
                (cx, cy), _ = cv2.minEnclosingCircle(c)
                d = float(np.hypot(cx - pred[0] * s, cy - pred[1] * s))
                if d > gate and self.last is not None and self.last.found:
                    continue
                score /= 1.0 + d / max(gate * 0.5, 1.0)
            if score > best_score:
                best, best_score = c, score
        self.last_t = t
        if best is None:
            self.miss += 1
            ls = self.last
            if pred is None or ls is None:
                obs = FrameObs(t, False, H=float(H0))
            else:
                obs = FrameObs(t, False, float(pred[0]), float(pred[1]), float(pred[0] - self.cum[0]), float(pred[1] - self.cum[1]), ls.size, ls.aspect, ls.lum,
                               0.0, ls.bbox, 0.0, ls.crop, None, float(H0))
            self.last = obs
            return obs
        self.miss = 0
        if colour and cv2.contourArea(best) > 0:
            self.area_ref = 0.9 * (self.area_ref or cv2.contourArea(best)) + 0.1 * cv2.contourArea(best)
        if colour and self.mode == "coin" and self.n % 6 == 0 and self.lab_lo is not None:
            # white balance and shadow drift during a clip: re-fit the colour range on the tracked blob (slowly, with floors on b*)
            mk = np.zeros((hh, ww), np.uint8); cv2.drawContours(mk, [best], -1, 255, -1)
            px = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)[mk > 0]
            if len(px) > 80:
                lo = np.percentile(px, 3, axis=0) - np.array([25, 6, 6]); hi = np.percentile(px, 97, axis=0) + np.array([25, 6, 30])
                lo = np.array([max(lo[0], 40), max(lo[1], 112), max(lo[2], 141)]); hi = np.array([255, min(hi[1], 143), min(hi[2], 215)])
                self.lab_lo = tuple(int(0.7 * a + 0.3 * b) for a, b in zip(self.lab_lo, lo)); self.lab_hi = tuple(int(0.7 * a + 0.3 * b) for a, b in zip(self.lab_hi, hi))
        mu = cv2.moments(best)
        cxs, cys = mu["m10"] / mu["m00"], mu["m01"] / mu["m00"]
        cov = np.array([[mu["mu20"], mu["mu11"]], [mu["mu11"], mu["mu02"]]]) / mu["m00"]
        ev = np.clip(np.linalg.eigvalsh(cov), 1e-6, None)
        cx, cy = cxs / s, cys / s                                     # original-resolution pixel coordinates
        size = 4.0 * np.sqrt(ev[1]) / s
        aspect = float(np.sqrt(ev[0] / ev[1]))
        xs, ys, ws, hs = cv2.boundingRect(best)
        bbox = (int(xs / s), int(ys / s), int(ws / s), int(hs / s))
        x, y, w, h = bbox
        x0, y0 = max(x, 0), max(y, 0)
        patch = frame_bgr[y0:y + h, x0:x + w]
        mask_small = np.zeros((hs, ws), np.uint8); cv2.drawContours(mask_small, [best - np.array([xs, ys])], -1, 255, -1)
        mask = cv2.resize(mask_small, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_NEAREST) if patch.size else mask_small
        lum = float(cv2.mean(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), mask)[0] / 255.0) if patch.size else 0.0
        sharp = float(cv2.Laplacian(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if patch.size > 16 else 0.0
        side = int(max(w, h) * 1.5) + 2
        gx0, gy0 = int(cx - side / 2), int(cy - side / 2)
        full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        pad = cv2.copyMakeBorder(full, side, side, side, side, cv2.BORDER_REPLICATE)
        crop = cv2.resize(pad[gy0 + side:gy0 + 2 * side, gx0 + side:gx0 + 2 * side], (CROP, CROP), interpolation=cv2.INTER_AREA)
        pips = None
        if self.mode == "dice" and patch.size and aspect > 0.55:
            pips, _, _ = count_pips(patch, mask)
        if self.mode == "coin" and colour and patch.size and size >= 60 and aspect > 0.75 and self.n % 2 == 0:
            from .coinfaces import get_matcher
            m_ = get_matcher()
            if m_.ready:                                   # inlier counts against the enrolled heads / tails references
                nh, nt = m_.evidence(patch, exclude=self.coin_exclude)
                pips = np.array([nh, nt], float) if nh + nt > 0 else None
        if self.kf.x is None:
            self.kf.init(cx, cy); q = 0.6
        else:
            resid = float(np.hypot(cx - pred[0], cy - pred[1])) if pred is not None else 0.0
            self.kf.update([cx, cy])
            q = float(0.4 + 0.6 * np.exp(-resid / max(2.0 * size, 1.0)))
        obs = FrameObs(t, True, float(cx), float(cy), float(cx - self.cum[0]), float(cy - self.cum[1]), float(size), aspect, lum, q, bbox, sharp, crop, pips,
                       float(H0), best)
        self.last = obs
        return obs


def to_raw(obs: list[FrameObs]) -> tuple[RawObs, np.ndarray]:
    """Convert tracked frames to RawObs (coordinates normalised by the frame height) and the stacked crops (N,64,64)."""
    t0 = obs[0].t
    H = obs[0].H
    crops = np.stack([o.crop if o.crop is not None else np.zeros((CROP, CROP), np.uint8) for o in obs])
    w = max((o.pips.size for o in obs if o.pips is not None), default=0)      # dice: 6 pip probabilities, coin: 2 match counts
    pips = np.stack([o.pips if o.pips is not None else np.zeros(w) for o in obs]) if w else np.zeros((len(obs), 0))
    raw = RawObs(np.array([o.t - t0 for o in obs]), np.array([o.sx for o in obs]) / H, np.array([o.sy for o in obs]) / H,
                 np.array([o.size for o in obs]) / H, np.array([o.aspect for o in obs]), np.array([o.lum for o in obs]),
                 np.array([o.quality for o in obs]), None, pips if w and pips.any() else None)
    return raw, crops
