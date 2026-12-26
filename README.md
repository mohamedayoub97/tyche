<p align="center">
  <img src="assets/icon-192.png" width="96" alt="Tyché logo: a gold coin carrying the three pips of a die">
</p>

<h1 align="center">Tyché</h1>

<p align="center"><b>Probabilistic outcome estimation for coin flips and dice throws from video.</b><br>
Track the object, estimate the physics, read the resting face, and say <i>"uncertain"</i> when the evidence is not there.</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2CC4BF"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-2CC4BF">
  <img alt="Tested on Python 3.12" src="https://img.shields.io/badge/tested%20on-3.12-555">
  <a href="https://github.com/mohamedayoub97/tyche/actions"><img alt="tests" src="https://github.com/mohamedayoub97/tyche/actions/workflows/ci.yml/badge.svg"></a>
</p>

<p align="center"><a href="https://mohamedayoub97.github.io/tyche/">Project page</a> · <a href="https://github.com/mohamedayoub97/tyche">GitHub</a> · <a href="CHANGELOG.md">Changelog</a></p>

<p align="center"><img src="assets/images/models.gif" width="640" alt="The 3D gold coin flipping and the 3D ivory die in Tyché"></p>

## Overview

Tyché is a desktop application (PySide6 + PyTorch + OpenCV) that watches a coin flip or a dice throw, live from a camera or from an
uploaded video, **even a clip that was cut before the object stopped**, and returns a probability distribution over the outcome
(Heads/Tails, or faces 1 to 6) with an honest confidence.

**Why.** The physics of tossed coins and dice is deterministic but chaotic (Diaconis et al. 2007, Strzałko et al. 2008, Kapitaniak et al.
2012). How much of it a camera can resolve is an empirical question. Tyché is an instrument for asking it: it combines ballistic
and rigid-body estimators with neural networks, keeps every trial, and measures its own accuracy from outcomes you confirm.

**What it is not.** It is not a magic predictor. At phone frame rates the spin of a flipped coin cannot be resolved, so for such
footage Tyché reads the **face that ends up facing the camera** and refuses to guess when that face is unreadable. See [Honest status](#honest-status).

**Intended users.** Students and researchers in applied mechanics or computer vision, and anyone curious about how predictable a toss really is.

## Demonstration

All screenshots below come from the running application, analysing **synthetic clips** rendered by the project's simulator
(`scripts/make_test_clip.py`); no private footage is shown. Regenerate them with `python -m scripts.make_docs_assets screens`.

| Dice clip: 3D die, probabilities, timeline | Coin clip cut at 60 % of the flight |
|---|---|
| ![Dice analysis](assets/images/analysis_dice.png) | ![Coin analysis](assets/images/analysis_coin_side.png) |

More pages: [Replay](assets/images/replay.png), [Dataset](assets/images/dataset.png), [Training](assets/images/training.png),
[Performance](assets/images/performance.png), [Settings](assets/images/settings.png).

**Workflow.** Open a video (or start the camera), let Tyché track the object, read the estimate and its confidence, press the button of the
**actual** result, and let the confirmed trials feed controlled retraining.

**Reproduce an example from the command line** (no GUI needed):

```bash
python examples/analyze_clip.py examples/sample_dice.mp4 --mode dice
python examples/analyze_clip.py examples/sample_coin_side.mp4 --mode coin --view side
```

Measured output on the bundled synthetic clips (ground truth from the simulator: the die lands on **1**, the coin on **Tails**):

| Clip | Estimate | Note |
|---|---|---|
| `sample_dice.mp4` (120 fps) | **1**, 96 % | die tracked in 107 of 118 frames, pips read at rest |
| `sample_coin_side.mp4` (240 fps, cut at 60 % of the flight) | Heads, 54 %, **flagged uncertain** | wrong, but correctly low-confidence |

## Features

- **Live camera or uploaded video**, including clips cut before the end; frame-by-frame review with a prediction-evolution plot.
- **Tracking that survives a hand-held phone**: colour-model tracker (CIE-Lab, learned from the first frames) with global camera-motion compensation.
- **Dice**: classical pip counting at full resolution fused with a CNN, plus a Markov tumble model for the remaining motion.
- **Coins**: side-on spin analysis (Bayesian posterior over spin rate, axis, direction; Keller/Diaconis model) or, for hand-held top views, resting-face recognition by feature matching against enrolled photos of *your* coin.
- **Four cooperating networks** (frame CNN, GRU, temporal CNN, kinematic MLP) plus a learned log-linear ensemble; disagreement is reported as epistemic uncertainty.
- **Honesty by construction**: unusable components are excluded and reported, never faked; aliasing, blur and missing evidence set an *uncertain* flag.
- **Controlled learning from your confirmations**: experiment-level train/validation/test splits, replayed synthetic samples, optional elastic weight consolidation, held-out comparison, versioned models with rollback.
- **Measured performance only**: accuracy, precision/recall/F1, confusion matrix, calibration (ECE, reliability), inference latency, processing FPS.
- **3D views** of an ivory die and a gold coin (photo-textured, orbitable) drawn without OpenGL.
- Lens calibration (chessboard), region of interest, recording, replay, dataset management, CSV export.

## How it works

```
camera / video ──► tracker ──► per-frame measurements ──► components ──► ensemble ──► estimate + confidence + flags
                   colour model   centroid, size, silhouette  FrameCNN / pip counter / face matcher
                   Kalman filter  aspect, shading, 64x64 crop physics posterior (coin)  Markov model (dice)
                   camera-motion  pips / face-match evidence  GRU, temporal CNN, kinematic MLP
                   compensation
```

1. **Tracking** (`tyche/vision/tracker.py`): the object's colour range is learned in CIE-Lab from the first frames (ivory die, gold coin); candidates are scored by size continuity, compactness and a Kalman prediction. Phase correlation removes global camera shake.
2. **Measurements**: centroid, size, silhouette aspect `sqrt(λmin/λmax)`, luminance, a 64×64 crop, and classical face evidence (pips of a die, SIFT matches of a coin face).
3. **Physics** (`tyche/physics/`): a parabola fit gives the landing time and a px/m scale from gravity; for a side-on coin a Bayesian lattice posterior over spin rate, axis and direction gives P(heads); for dice a Markov model of the remaining tumbles. Every equation cites its source in the docstring.
4. **Networks** (`tyche/models/`): trained on simulated rigid-body tosses and fine-tunable on your confirmed trials.
5. **Ensemble** (`tyche/engine.py`): learned log-linear pooling with temperature scaling; mutual information between components drives the uncertainty flag.

Details: [docs/architecture.md](docs/architecture.md), references: [docs/references.md](docs/references.md).

## Technologies Used

Python · PySide6 (Qt for Python) · PyTorch · OpenCV (including SIFT) · NumPy · pyqtgraph · SQLite. No cloud service; everything runs locally.

## Installation

Requirements: Python 3.10 or newer (tested on 3.12), about 2 GB of disk for PyTorch, a camera for live use (optional).
Linux, macOS and Windows are supported by the dependencies; **tested here on Linux only** (headless, Qt offscreen).

```bash
git clone https://github.com/mohamedayoub97/tyche.git
cd tyche

python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Smaller CPU-only PyTorch (recommended if you have no NVIDIA GPU): install it first with
`pip install torch --index-url https://download.pytorch.org/whl/cpu`, then run the command above.

Optionally install the package and the `tyche` command: `pip install -e .`

## Usage

```bash
python main.py            # or: python -m tyche      # or, after pip install -e .: tyche
```

1. Choose **Coin** or **Dice** in the Analysis bar.
2. **Open video**, or **Start camera** then **Begin recording** / **End recording and analyse**.
3. Read the estimate. A flagged *uncertain* result lists its reasons.
4. Press the button of the **actual** result to add the trial to your dataset.
5. After at least 12 confirmed training experiments (and 3 validation ones), **Training > Fine-tune on confirmed trials**. A new model is promoted only if it improves on held-out experiments.

Try it without a camera: `python -m scripts.make_test_clip coin test.mp4 --seed 3 --fps 240 --cut 0.6` renders a synthetic clip.

**Coins filmed by hand from above.** Set *Coin view: from above*, then enrol one sharp close-up photo of each face in
**Settings > Coin faces** (the repository ships references for the Tunisian 100 millimes coin). Only the resting face is read.
**Coins filmed side-on at 200+ fps:** set *Coin view: side-on*; the spin is analysed.

## Project Structure

```
tyche/                 application package
  vision/              tracker, coin-face matcher, lens calibration
  physics/             rigid-body simulator, ballistic fit, coin posterior, dice Markov model
  models/              neural networks and kinematic summaries
  learn/               trainer (replay, EWC), retraining pipeline, registry, evaluation
  gui/                 PySide6 pages and custom-painted widgets (3D coin/die, timeline)
  engine.py            ensemble prediction and uncertainty flags
  storage.py           SQLite + npz trials, experiment-level splits
scripts/               pre-training, test-clip renderer, docs-asset generator, real-clip evaluation
examples/              synthetic sample clips and a headless analysis script
tests/                 automated tests (physics, vision, learning, engine, GUI smoke test)
models_store/          pre-trained weights (trained on simulated data only)
assets/                favicon, screenshots, coin face references and textures
docs/                  architecture, camera guide, testing, assets and licences, references
index.html             project landing page (static, no build step)
```

## Configuration

Settings are stored in `data/settings.json` (created on first run, git-ignored) and edited on the **Settings** page: camera index,
resolution and FPS, compute device (`cpu`/`cuda`), overhead-light assumption, landing-surface row, confidence and disagreement
thresholds, minimum tracked frames, spin search limit. The environment variable `TYCHE_HOME` relocates the data directory and the model store.
No API keys or accounts are used.

## Honest status

Measured on 25 December 2026. **All networks are pre-trained on simulated physics only** (400 coin and 400 dice tosses, small compute
budget) **and have not been validated on a real dataset.** On the simulated hold-out set: GRU and temporal CNN are near chance for coins
(50 to 59 %) and weak for dice; the kinematic MLP reaches 61 % (coin) and 48 % (dice); the frame CNN is perfect only on rendered glyphs.
What does work on real footage:

| Real hand-held phone clip (1080×1920, not distributed) | Result | Checked |
|---|---|---|
| 2 dice clips (31 and 42 fps) | 1 (98 %), 2 (96 %) | by eye, both correct |
| 6 coin clips, 60 fps, top view | 4 read (Heads, Tails, Heads, Tails), **2 reported undecided** | the 4 by eye, all correct |

Limits: the coin result is the *resting face* (the flip itself is not analysed at 60 fps), the face matcher needs a reasonably sharp,
large coin, tracking can fail under strongly tinted light or when the object matches the background colour, and the sample sizes are tiny.
Details and the reproduction recipe: [docs/testing.md](docs/testing.md). A live camera was **not** available during development, so live capture is untested.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not load the Qt platform plugin "xcb"` (Linux) | `sudo apt install libxcb-cursor0 libxkbcommon-x11-0` (Qt 6.5+ needs `libxcb-cursor0`). |
| Installation is huge or fails with "No space left" | Install the CPU-only PyTorch wheel first (see Installation). |
| `ImportError: libGL.so.1` | `sudo apt install libgl1` or use `opencv-python-headless` (the GUI does not need OpenCV windows). |
| Two OpenCV packages conflict (`cv2` import errors) | `pip uninstall opencv-python opencv-python-headless opencv-contrib-python` then `pip install opencv-python`. |
| "Cannot open camera N" | Try another index in Settings (use *Detect cameras*); grant camera permission (macOS: System Settings > Privacy > Camera). |
| Coin result is *undecided* | The landed coin is too small or blurred, or no face references are enrolled. Film closer and in focus, or add references in Settings. |
| Everything is *uncertain* for a coin | A flip at 30 to 60 fps is aliased by physics, not by a bug; use 200+ fps side-on, or the top-view mode. |
| Slow processing | Lower the camera resolution; the tracker works on a downscaled copy but crops the coin at full resolution. |

## Roadmap

- Validate and improve the networks on a real labelled dataset (collect, confirm, publish a small open dataset).
- Detect the camera view automatically instead of the *from above / side-on* switch.
- Stereo or depth cameras for a real 3D orientation of dice.
- Learned face recognition for coins to read blurred landings.
- Packaged installers for Windows and macOS; tested live-camera paths on all three systems.

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md); changes are listed in [CHANGELOG.md](CHANGELOG.md).

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## License

[MIT](LICENSE). Third-party components keep their own licences (PySide6 is LGPL-3.0, PyTorch BSD-style, OpenCV Apache-2.0).
Image assets and their provenance are listed in [docs/assets-and-licenses.md](docs/assets-and-licenses.md); **read it before publishing a fork.**
