"""Coin-face recognition by local-feature matching against enrolled reference crops.

A hand-thrown coin cannot be resolved frame by frame at phone frame rates, so for such clips the outcome is the face that is
lying up once the coin has settled. A real coin's two faces look nothing like the synthetic glyphs the FrameCNN was pre-trained
on; rather than guess, each face is enrolled from photos of YOUR coin (assets/coin_faces/{heads,tails}/*.png and
data/coin_faces/...). A crop is matched to each reference with SIFT descriptors (Lowe ratio test) and a RANSAC similarity
transform (rotation + scale are free, since the coin lands at any angle); the inlier counts n_H and n_T are the evidence.
Reference files are named <source>_<frame>.png; `exclude` lets an evaluation leave out the references of the clip under test.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import DATA_DIR, ROOT

SIDE = 256


class CoinFaceMatcher:
    def __init__(self, dirs: list[Path] | None = None):
        self.sift = cv2.SIFT_create(nfeatures=600)
        self.bf = cv2.BFMatcher()
        self.clahe = cv2.createCLAHE(2.0, (4, 4))
        dirs = dirs or [ROOT / "assets" / "coin_faces", DATA_DIR / "coin_faces"]
        self.refs: dict[str, list[tuple[str, list, np.ndarray]]] = {"heads": [], "tails": []}
        for d in dirs:
            for face in self.refs:
                for p in sorted((Path(d) / face).glob("*.png")) if (Path(d) / face).exists() else []:
                    img = cv2.imread(str(p))
                    if img is not None:
                        kp, des = self._feat(img)
                        if des is not None and len(kp) >= 10:
                            self.refs[face].append((p.stem, [k.pt for k in kp], des))

    @property
    def ready(self) -> bool:
        return bool(self.refs["heads"]) and bool(self.refs["tails"])

    def _feat(self, bgr: np.ndarray):
        g = cv2.cvtColor(cv2.resize(bgr, (SIDE, SIDE), interpolation=cv2.INTER_AREA if min(bgr.shape[:2]) > SIDE else cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
        return self.sift.detectAndCompute(self.clahe.apply(g), None)

    def _inliers(self, pts_q, des_q, ref) -> int:
        _, pts_r, des_r = ref
        m = self.bf.knnMatch(des_q, des_r, k=2)
        good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
        if len(good) < 5:
            return 0
        pa = np.float32([pts_q[g.queryIdx] for g in good]); pb = np.float32([pts_r[g.trainIdx] for g in good])
        _, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=6)
        return int(inl.sum()) if inl is not None else 0

    def evidence(self, crop_bgr: np.ndarray, exclude: str | None = None) -> tuple[int, int]:
        """Best inlier count against any heads reference and any tails reference."""
        if crop_bgr is None or crop_bgr.size == 0 or not self.ready:
            return 0, 0
        kp, des = self._feat(crop_bgr)
        if des is None or len(kp) < 8:
            return 0, 0
        pts = [k.pt for k in kp]
        best = {}
        for face, refs in self.refs.items():
            best[face] = max([self._inliers(pts, des, r) for r in refs if not (exclude and r[0].startswith(exclude))] or [0])
        return best["heads"], best["tails"]


def probs_from_counts(nh: int, nt: int, min_total: int = 10) -> np.ndarray | None:
    """Heads/tails probabilities from inlier counts; None when the match is too weak to say anything."""
    if nh + nt < min_total:
        return None
    p = (nh + 1.0) / (nh + nt + 2.0)
    return np.array([p, 1 - p])


_MATCHER: CoinFaceMatcher | None = None


def get_matcher(reload: bool = False) -> CoinFaceMatcher:
    global _MATCHER
    if _MATCHER is None or reload:
        _MATCHER = CoinFaceMatcher()
    return _MATCHER


def enrol(image_bgr: np.ndarray, face: str, name: str) -> Path:
    """Add a reference crop for `face` ('heads' or 'tails') to the user's data folder and reload the matcher."""
    d = DATA_DIR / "coin_faces" / face
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.png"
    cv2.imwrite(str(p), image_bgr)
    get_matcher(reload=True)
    return p
