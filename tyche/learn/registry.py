"""Model registry with versioning. Each model name has numbered versions and one active version.
Promotion is decided by the trainer (candidate vs active on held-out data); older versions are never deleted."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from ..config import MODELS_DIR


class Registry:
    def __init__(self, root: Path = MODELS_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.index: dict = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}

    def _flush(self) -> None:
        self.index_path.write_text(json.dumps(self.index, indent=2))

    def names(self) -> list[str]:
        return sorted(self.index)

    def versions(self, name: str) -> dict:
        return self.index.get(name, {}).get("versions", {})

    def active(self, name: str) -> str | None:
        return self.index.get(name, {}).get("active")

    def meta(self, name: str, version: str | None = None) -> dict:
        version = version or self.active(name)
        return self.versions(name).get(version, {}) if version else {}

    def _next(self, name: str) -> str:
        return f"v{len(self.versions(name)) + 1:04d}"

    def save_torch(self, name: str, model: torch.nn.Module, arch: dict, meta: dict, activate: bool) -> str:
        ver = self._next(name)
        d = self.root / name
        d.mkdir(exist_ok=True)
        torch.save({"state": model.state_dict(), "arch": arch, "extra": meta.get("extra")}, d / f"{ver}.pt")
        meta = {k: v for k, v in meta.items() if k != "extra"}
        meta.update(created=time.strftime("%Y-%m-%d %H:%M:%S"), file=f"{name}/{ver}.pt", kind="torch")
        self.index.setdefault(name, {"active": None, "versions": {}})["versions"][ver] = meta
        if activate or self.index[name]["active"] is None:
            self.index[name]["active"] = ver
        self._flush()
        return ver

    def save_json(self, name: str, payload: dict, meta: dict, activate: bool) -> str:
        ver = self._next(name)
        d = self.root / name
        d.mkdir(exist_ok=True)
        (d / f"{ver}.json").write_text(json.dumps(payload))
        meta = dict(meta, created=time.strftime("%Y-%m-%d %H:%M:%S"), file=f"{name}/{ver}.json", kind="json")
        self.index.setdefault(name, {"active": None, "versions": {}})["versions"][ver] = meta
        if activate or self.index[name]["active"] is None:
            self.index[name]["active"] = ver
        self._flush()
        return ver

    def load(self, name: str, version: str | None = None):
        version = version or self.active(name)
        if version is None:
            return None
        info = self.versions(name).get(version)
        if info is None:
            return None
        p = self.root / info["file"]
        if not p.exists():
            return None
        if info["kind"] == "json":
            return json.loads(p.read_text())
        return torch.load(p, map_location="cpu", weights_only=False)

    def set_active(self, name: str, version: str) -> None:
        if version not in self.versions(name):
            raise KeyError(f"{name} has no version {version}")
        self.index[name]["active"] = version
        self._flush()
