"""Central configuration: paths, constants and user-adjustable settings (persisted as JSON)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(os.environ.get("TYCHE_HOME", Path(__file__).resolve().parent.parent))
DATA_DIR = ROOT / "data"
CLIPS_DIR = DATA_DIR / "clips"
TRIALS_DIR = DATA_DIR / "trials"
MODELS_DIR = ROOT / "models_store"
SETTINGS_PATH = DATA_DIR / "settings.json"
DB_PATH = DATA_DIR / "tyche.sqlite"

G = 9.81                      # m s^-2, standard gravity
FRAME_H = 720.0               # reference height used to normalise pixel coordinates
CROP = 64                     # side of the square crop fed to FrameCNN

COIN_CLASSES = ["Heads", "Tails"]
DICE_CLASSES = ["1", "2", "3", "4", "5", "6"]
COIN_FACE_CLASSES = ["Heads", "Tails", "Edge"]          # FrameCNN output for coins
DICE_FACE_CLASSES = ["1", "2", "3", "4", "5", "6", "None"]  # FrameCNN output for dice

# Column layout of the per-frame observation tensor fed to temporal networks.
COIN_COLS = ["dt", "x", "y", "size", "aspect", "lum", "motion", "p_head", "p_tail", "p_edge", "quality", "bounce"]
DICE_COLS = ["dt", "x", "y", "size", "squareness", "lum", "motion", "p1", "p2", "p3", "p4", "p5", "p6", "p_none", "quality", "bounce"]
SUMMARY_DIM = 16


@dataclass
class Settings:
    camera_index: int = 0
    cam_width: int = 1280
    cam_height: int = 720
    cam_fps: int = 60
    device: str = "cpu"                 # "cpu" or "cuda"
    light_above: bool = True            # shading cue assumes overhead light (see physics.estimators)
    coin_view: str = "above"           # "above": hand-held / top-down, only the resting face is read; "side": spin is analysed
    bounce_mode: bool = False           # False: coin caught in hand, True: lands on a surface
    surface_y_px: float = -1.0          # image row of the landing surface, <0: launch height
    object_diameter_mm: float = 24.0    # reference size for the px/m scale cross-check
    min_frames: int = 6
    conf_threshold: float = 0.65
    disagreement_threshold: float = 0.20
    min_quality: float = 0.5
    omega_max: float = 350.0            # rad/s, upper bound of the coin spin search grid
    retrain_min_trials: int = 12
    last_experiment: str = "Untitled experiment"
    calibration_file: str = ""

    def save(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls) -> "Settings":
        if SETTINGS_PATH.exists():
            try:
                raw = json.loads(SETTINGS_PATH.read_text())
                return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})
            except (OSError, ValueError, TypeError):
                pass
        return cls()


def ensure_dirs() -> None:
    for d in (DATA_DIR, CLIPS_DIR, TRIALS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

BOUNCE_SIGMA = 1.0   # rad, prior phase noise added to the coin angle when it lands on a surface (see physics.estimators)
