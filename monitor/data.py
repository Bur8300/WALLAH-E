"""Episodes for M1, from SAFE's released rollouts or from ours, in one form."""
import json
import pickle
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np

from monitor.probe import pool


class Episode(NamedTuple):
    task: int
    init: int
    success: bool
    x: np.ndarray                 # (T, 4096) float16, mean over the action tokens
    eef_pos: Optional[np.ndarray] = None
    path: Optional[str] = None    # e.g. seed7/task04/init012


def load_ours(out, config="open_loop", seed=7, tasks=range(10)):
    """Episodes from <out>/<config>, without the steps where recovery drove the arm."""
    root, episodes = Path(out, config), []
    for meta_path in sorted(root.glob(f"seed{seed}/task*/init*.json")):
        meta = json.loads(meta_path.read_text())
        if meta["task"] not in tasks:
            continue
        with np.load(meta_path.with_suffix(".npz")) as arrays:
            x, eef_pos = pool(arrays["features"]).astype(np.float16), arrays["eef_pos"]
        ok = ~np.isnan(x).any(axis=1)
        episodes.append(Episode(meta["task"], meta["init"], meta["success"], x[ok], eef_pos[ok],
                                meta_path.relative_to(root).with_suffix("").as_posix()))
    return episodes


def load_safe(folder):
    """SAFE's LIBERO-10 folder, 2025_01_09 in its archive. Episode i starts from initial state i.

    Unpickles the files, which can run code: only use the archive linked in SAFE's README.
    """
    episodes = []
    for path in sorted(Path(folder).glob("*.pkl")):
        with open(path, "rb") as f:
            r = pickle.load(f)
        hidden = r["hidden_states"]
        hidden = np.stack([h.float().numpy() for h in hidden])  # (T, 7, 4096), a list or a tensor
        init = r["episode_idx"] if "episode_idx" in r else r["eposide_idx"]  # sic
        episodes.append(Episode(int(r["task_id"]), int(init), bool(r["episode_success"]),
                                pool(hidden).astype(np.float16)))
    return episodes
