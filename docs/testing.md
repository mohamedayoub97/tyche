# Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q                       # 23 tests without private clips, 30 with them
python -m pyflakes tyche scripts tests main.py
```

What the tests cover: rigid-body simulator (ballistics, angular-momentum conservation, dice come to rest on a face), estimators (parabola scale from gravity,
Markov model, coin posterior better than chance, flat posterior without information), storage and registry, held-out promotion logic of retraining,
tracker and pip counter, camera-shake compensation, engine honesty flags, and a GUI smoke test under Qt's offscreen platform.
The GUI is **not** exercised with a physical camera.

## Real-clip tests (private clips)

`tests/test_real_videos.py` runs the whole pipeline on hand-held phone clips. They show a hand and a room, so they are **not distributed**; the tests are skipped when
`tests/videos/*.mp4` is absent. To reproduce on your own footage put clips in `tests/videos/` and run `python -m scripts.run_test_videos`.
Coin references are leave-one-clip-out: references named `v13<clip>_<frame>.png` are excluded when evaluating that clip.
The results measured by the author are in [real_video_results.md](real_video_results.md); the ground truth was checked by eye on the sharpest final frames.

## What was not verified

- Live camera capture (no camera was available).
- Windows and macOS (Linux only).
- A clean-environment install of PyTorch from PyPI on the author's machine (disk space); the dependency list was checked against the installed versions and imports.
- The GitHub Actions workflow and the landing page in a real browser.
