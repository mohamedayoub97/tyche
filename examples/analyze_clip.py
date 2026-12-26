"""Analyse one video without the GUI and print the estimate.

    python examples/analyze_clip.py examples/sample_coin_side.mp4 --mode coin --view side
    python examples/analyze_clip.py examples/sample_dice.mp4 --mode dice

--view side   : coin spin is analysed (needs a side-on camera and a high frame rate)
--view above  : only the resting face is read (hand-held / top-down; needs enrolled face references)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tyche.config import Settings  # noqa: E402
from tyche.engine import Engine  # noqa: E402
from tyche.learn.registry import Registry  # noqa: E402
from tyche.vision.tracker import Tracker, to_raw  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip"); ap.add_argument("--mode", choices=["coin", "dice"], required=True)
    ap.add_argument("--view", choices=["above", "side"], default="above"); ap.add_argument("--lands-on-surface", action="store_true")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.clip)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.clip}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    tracker, obs = Tracker(mode=a.mode), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        obs.append(tracker.process(frame, len(obs) / fps))
    raw, crops = to_raw(obs[1:])
    engine = Engine(Registry(), Settings(coin_view=a.view))
    evidence = engine.frame_evidence(a.mode, crops, raw.pips)
    if evidence is not None:
        raw = raw.with_probs(evidence)
    pred = engine.analyze(raw, a.mode, a.lands_on_surface or a.mode == "dice")
    print(json.dumps(dict(clip=Path(a.clip).name, frames=len(obs), tracked=sum(o.found for o in obs), fps=round(fps, 1), estimate=pred.top,
                          probabilities={c: round(p, 3) for c, p in zip(pred.classes, pred.probs)}, uncertain=pred.uncertain,
                          reasons=pred.reasons, components={k: v["note"] for k, v in pred.components.items() if v.get("used")}), indent=2))


if __name__ == "__main__":
    main()
