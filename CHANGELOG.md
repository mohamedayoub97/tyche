# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-25

First public release.

### Added
- Desktop application with Analysis, Replay, Dataset, Training, Performance and Settings pages.
- Ensemble of a frame CNN, GRU, temporal CNN and kinematic MLP with a learned pooling layer; honest uncertainty flags.
- Physics estimators: ballistic fit with gravity-calibrated scale, Bayesian coin spin posterior, dice Markov tumble model.
- Rigid-body simulator for synthetic pre-training data; pre-trained weights (simulation only).
- Colour-model tracker robust to a hand-held camera, camera-motion compensation, classical pip counter for dice.
- Resting-face recognition for coins by SIFT matching against enrolled reference photos; *from above* and *side-on* coin views.
- Photo-textured 3D gold coin and ivory 3D die drawn without OpenGL.
- Experiment-level dataset splits, controlled retraining (replay, EWC, held-out promotion), model registry with rollback.
- Lens calibration, region of interest, recording and replay, CSV export.
- Examples, tests (including a GUI smoke test), documentation, landing page and favicon.

### Notes
- Neural networks are validated on simulation only; see the README section *Honest status*.
- Live camera capture and Windows/macOS were not tested.
