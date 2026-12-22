"""Episode bookkeeping: what to run, what is finished, and crash-safe saving.

Layout: <root>/<config>/seed7/task03/init012.{npz,json}. The .json is written
last, so an episode counts as finished only once all of its data is on disk.
"""
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

DRIVE_MOUNT = "/content/drive"


class Episode(NamedTuple):
    config: str
    seed: int
    task: int
    init: int


def parse_ranges(spec):
    """'0-3,7' -> [0, 1, 2, 3, 7]"""
    values = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        lo, hi = int(lo), int(hi or lo)
        if hi < lo:
            raise ValueError(f"descending range: {part!r}")
        values.extend(range(lo, hi + 1))
    return values


def plan(config, seeds, tasks, inits):
    # Task outermost, so a worker rarely has to rebuild the simulator.
    return [Episode(config, s, t, i) for t in tasks for s in seeds for i in inits]


def shard(episodes, index, count):
    n = len(episodes)
    return episodes[n * index // count: n * (index + 1) // count]


def require_drive_mounted(out, ismount=os.path.ismount):
    # Without the mount, Colab silently writes to the VM's disk, which is lost.
    if str(out).startswith(DRIVE_MOUNT) and not ismount(DRIVE_MOUNT):
        raise RuntimeError(f"Google Drive is not mounted at {DRIVE_MOUNT}")


def _write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


class Store:
    def __init__(self, root):
        self.root = Path(root)

    def _base(self, ep):
        return self.root / ep.config / f"seed{ep.seed}" / f"task{ep.task:02d}" / f"init{ep.init:03d}"

    def arrays_path(self, ep):
        return self._base(ep).with_suffix(".npz")

    def meta_path(self, ep):
        return self._base(ep).with_suffix(".json")

    def is_done(self, ep):
        return self.meta_path(ep).exists() and self.arrays_path(ep).exists()

    def pending(self, episodes):
        return [ep for ep in episodes if not self.is_done(ep)]

    def save(self, ep, arrays, meta):
        _write_atomic(self.arrays_path(ep), lambda f: np.savez(f, **arrays))
        text = json.dumps({**ep._asdict(), **meta}, indent=1)
        _write_atomic(self.meta_path(ep), lambda f: f.write(text.encode()))

    def results(self, config):
        paths = sorted((self.root / config).glob("seed*/task*/init*.json"))
        return [json.loads(p.read_text()) for p in paths]

    def check_settings(self, config, settings):
        """Refuse to mix episodes recorded under different settings."""
        path = self.root / config / "settings.json"
        if not path.exists():
            text = json.dumps(settings, indent=1)
            _write_atomic(path, lambda f: f.write(text.encode()))
            return
        saved = json.loads(path.read_text())
        if saved != settings:
            raise ValueError(f"{path} has {saved}, but this run uses {settings}; use a new --out")
