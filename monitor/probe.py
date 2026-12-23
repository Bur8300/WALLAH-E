"""M1: a small probe over OpenVLA's hidden states, after SAFE (NeurIPS 2025).

    score, tau_low, tau_high = load_probe(folder, init)
    score(features)  # every policy step

The folder holds probe_a.pt, probe_b.pt and thresholds.json, written by monitor.train.
"""
import json
from pathlib import Path

import numpy as np

# Initial states each probe was trained and calibrated on. SAFE's rollouts start from
# the same ones as ours, so a probe may only be used on the other half.
HALVES = {"a": range(0, 25), "b": range(25, 50)}


def held_out(init):
    """The probe that has not seen this initial state."""
    return next(name for name, inits in HALVES.items() if init not in inits)


def pool(features):
    """Mean over the 7 action tokens: (..., 7, dim) -> (..., dim) float32."""
    return np.asarray(features, np.float32).mean(axis=-2)


class Score:
    """Failure score in [0, 1] for one step at a time. Create one per episode."""

    def __init__(self, checkpoint):
        import torch
        from monitor.model import load_model
        self.torch, self.model = torch, load_model(checkpoint)
        self.device = next(self.model.parameters()).device
        self.reset()

    def reset(self):
        self.state = None

    def __call__(self, features):
        with self.torch.inference_mode():
            x = self.torch.from_numpy(pool(features)).to(self.device)
            logit, self.state = self.model(x[None, None], self.state)
            return self.torch.sigmoid(logit).item()


def load_probe(folder, init):
    """Returns (score, tau_low, tau_high) from the probe that did not train on this initial state."""
    name = held_out(init)
    taus = json.loads(Path(folder, "thresholds.json").read_text())[name]
    return Score(Path(folder, f"probe_{name}.pt")), taus["tau_low"], taus["tau_high"]
