"""Render a SYNTHETIC coin/dice video (physics simulator) to try the application without a camera.

    python -m scripts.make_test_clip coin out.mp4 --seed 3 --fps 240 --cut 0.6      # clip cut at 60 % of the toss
"""
import argparse
import json

from tyche.synth_video import render_clip

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["coin", "die"]); ap.add_argument("out")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fps", type=float, default=240); ap.add_argument("--cut", type=float, default=1.0)
ap.add_argument("--bounce", action="store_true")
a = ap.parse_args()
info = render_clip(a.kind, a.out, a.seed, a.fps, a.cut, True if a.bounce else None)
print(json.dumps(info), "(outcome index: coin 0=Heads 1=Tails, die 0..5 = faces 1..6)")
