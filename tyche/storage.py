"""SQLite + npz persistence of trials, labels and training runs.

Trials are split into train/validation/test by *whole experiment* (md5 of the trial uid), never by frame."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np

from .config import DB_PATH, TRIALS_DIR, ensure_dirs
from .features import RawObs

SCHEMA = """
CREATE TABLE IF NOT EXISTS trials(
  uid TEXT PRIMARY KEY, created TEXT, experiment TEXT, mode TEXT, source TEXT, fps REAL, n_frames INTEGER,
  bounce INTEGER, at_rest INTEGER, prediction TEXT, label INTEGER, label_source TEXT, split TEXT,
  model_versions TEXT, clip_path TEXT, npz_path TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, model TEXT, version TEXT, parent TEXT, promoted INTEGER,
  n_train INTEGER, n_val INTEGER, metrics TEXT, log TEXT);
"""


def split_of(uid: str) -> str:
    h = int(hashlib.md5(uid.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


class Store:
    def __init__(self, path: Path = DB_PATH):
        ensure_dirs()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    # ------------------------------------------------------------ trials
    def add_trial(self, mode: str, experiment: str, raw: RawObs, crops: np.ndarray, bounce: bool, prediction: dict | None,
                  at_rest: bool, source: str, clip_path: str = "", versions: dict | None = None, note: str = "") -> str:
        uid = uuid.uuid4().hex[:12]
        npz = TRIALS_DIR / f"{uid}.npz"
        np.savez_compressed(npz, t=raw.t, x=raw.x, y=raw.y, size=raw.size, aspect=raw.aspect, lum=raw.lum, quality=raw.quality,
                            probs=raw.probs if raw.probs is not None else np.zeros((0, 0)),
                            pips=raw.pips if raw.pips is not None else np.zeros((0, 0)), crops=crops)
        self.db.execute("INSERT INTO trials VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (uid, time.strftime("%Y-%m-%d %H:%M:%S"), experiment, mode, source, raw.fps, len(raw), int(bounce), int(at_rest),
                         json.dumps(prediction) if prediction else None, None, None, split_of(uid), json.dumps(versions or {}),
                         clip_path, str(npz), note))
        self.db.commit()
        return uid

    def load_arrays(self, uid: str) -> tuple[RawObs, np.ndarray]:
        row = self.get(uid)
        z = np.load(row["npz_path"])
        probs = z["probs"] if z["probs"].size else None
        pips = z["pips"] if "pips" in z.files and z["pips"].size else None
        return RawObs(z["t"], z["x"], z["y"], z["size"], z["aspect"], z["lum"], z["quality"], probs, pips), z["crops"]

    def update_probs(self, uid: str, probs: np.ndarray) -> None:
        row = self.get(uid)
        z = dict(np.load(row["npz_path"]))
        z["probs"] = probs
        np.savez_compressed(row["npz_path"], **z)

    def set_prediction(self, uid: str, prediction: dict, versions: dict) -> None:
        self.db.execute("UPDATE trials SET prediction=?, model_versions=? WHERE uid=?", (json.dumps(prediction), json.dumps(versions), uid))
        self.db.commit()

    def set_label(self, uid: str, label: int | None, source: str = "user") -> None:
        self.db.execute("UPDATE trials SET label=?, label_source=? WHERE uid=?", (label, source if label is not None else None, uid))
        self.db.commit()

    def get(self, uid: str) -> dict:
        r = self.db.execute("SELECT * FROM trials WHERE uid=?", (uid,)).fetchone()
        if r is None:
            raise KeyError(uid)
        return dict(r)

    def trials(self, mode: str | None = None, labeled: bool | None = None, split: str | None = None, source: str | None = None) -> list[dict]:
        q, a = "SELECT * FROM trials WHERE 1=1", []
        if mode:
            q += " AND mode=?"; a.append(mode)
        if labeled is True:
            q += " AND label IS NOT NULL"
        if labeled is False:
            q += " AND label IS NULL"
        if split:
            q += " AND split=?"; a.append(split)
        if source:
            q += " AND source=?"; a.append(source)
        return [dict(r) for r in self.db.execute(q + " ORDER BY created DESC", a).fetchall()]

    def delete(self, uid: str) -> None:
        row = self.get(uid)
        for p in (row["npz_path"], row["clip_path"]):
            if p and Path(p).exists():
                Path(p).unlink()
        self.db.execute("DELETE FROM trials WHERE uid=?", (uid,))
        self.db.commit()

    def counts(self) -> dict:
        out = {}
        for mode in ("coin", "dice"):
            rows = self.trials(mode)
            lab = [r for r in rows if r["label"] is not None]
            out[mode] = dict(total=len(rows), labeled=len(lab), **{s: sum(1 for r in lab if r["split"] == s) for s in ("train", "val", "test")})
        return out

    # ------------------------------------------------------------ runs
    def log_run(self, model: str, version: str, parent: str | None, promoted: bool, n_train: int, n_val: int, metrics: dict, log: str) -> None:
        self.db.execute("INSERT INTO runs(created,model,version,parent,promoted,n_train,n_val,metrics,log) VALUES(?,?,?,?,?,?,?,?,?)",
                        (time.strftime("%Y-%m-%d %H:%M:%S"), model, version, parent, int(promoted), n_train, n_val, json.dumps(metrics), log))
        self.db.commit()

    def runs(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM runs ORDER BY id DESC").fetchall()]
