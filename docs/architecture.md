# Architecture

## Data flow

```
frames ──► Tracker (vision/tracker.py) ──► FrameObs (centroid, size, aspect, luminance, crop, pips / face-match counts)
                                              │
                                  RawObs (features.py)  ◄── camera-motion-compensated, normalised by frame height
                                              │
             ┌────────────────────────────────┼─────────────────────────────────────┐
     FrameCNN (64x64 crop)          physics/estimators.py                   sequence networks
     face probabilities             parabola fit, coin posterior,           GRU, temporal CNN (net_input),
     pip counter / face matcher     dice Markov model, rest-time            kinematic MLP (models/summary.py)
             └────────────────────────────────┼─────────────────────────────────────┘
                                   Engine (engine.py): component pooling (stacking + temperature),
                                   mutual-information disagreement, uncertainty reasons ──► Prediction
```

## Components

| Module | Responsibility |
|---|---|
| `vision/tracker.py` | Lab colour-model detection (dice, coin), MOG2 fallback for static scenes, Kalman gating, phase-correlation camera compensation, pip counting |
| `vision/coinfaces.py` | SIFT + RANSAC matching of a coin crop against enrolled heads/tails references |
| `vision/calibration.py` | Chessboard lens calibration (Zhang 2000) and undistortion |
| `physics/rigid.py` | Euler's equations and impulsive contact: used **only** to generate synthetic training data and tests |
| `physics/estimators.py` | Ballistic fit, coin spin posterior, rest-time estimate, dice Markov model |
| `models/nets.py` | `FrameCNN`, `TemporalGRU`, `TemporalTCN`, `MotionMLP`, `Stacker` |
| `learn/` | Training utilities (replay, EWC), retraining with held-out promotion, model registry, metrics |
| `storage.py` | SQLite metadata + compressed arrays per trial; split by experiment id (md5), never by frame |
| `gui/` | Pages, background workers, painter-based widgets (no OpenGL) |

## Coin model

With the spin axis `a = (cos α, sin α, 0)` and phase `φ(t) = φ0 + ω t`, the normal is
`n = (sin φ sin α, −sin φ cos α, cos φ)`. The silhouette aspect is `max(κ|sin φ|, h/D)` with `κ = |cos α|`, the visible face is determined
by `sin φ`, and an overhead light adds a shading term whose sign resolves the spin direction. Face A lands up iff `cos φ(T) > 0` (no-bounce
limit); bounces and unmodelled wobble add Gaussian phase noise. The posterior over `(ω, φ0, κ, face identity)` is evaluated coarse-to-fine
on a lattice with a tempered likelihood. Aliasing or a spin axis aimed at the camera yields a flat posterior, i.e. P ≈ 0.5.

## Honesty rules enforced in code

1. A component without trained weights or without enough evidence is **excluded** and reported in `Prediction.components`.
2. If the object is at rest, only frame-level face evidence is pooled (the visible face is the outcome).
3. Confidence below the threshold, tracking quality below the minimum, aliasing, or disagreement between components all raise the `uncertain` flag with a reason.
4. Models trained only on simulation say so on every prediction.

## Continual learning

Fine-tuning never happens per frame. `learn/pipeline.py` mixes confirmed real trials with replayed synthetic ones, optionally adds an
EWC penalty, compares candidate and active model on held-out real experiments, saves every candidate as a new version and promotes it only if the
validation negative log-likelihood improves. Versions can be re-activated in the Training page.
