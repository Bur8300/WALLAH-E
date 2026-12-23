"""Train and calibrate the two M1 probes.

    python -m monitor.train --safe /content/safe_data/2025_01_09 --probes <folder>
    python -m monitor.train --rollouts /content/drive/MyDrive/wallah-e --probes <folder>

As in SAFE, every step gets its episode's outcome as label, episodes count
equally and classes are balanced. Each probe sees one half of the initial states:
17 of the 25 for fitting, the rest only for the thresholds.

The model and its settings were picked by 3-fold cross-validation within the
fitting parts. An LSTM on the full features, as in SAFE, overfitted there.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from monitor.data import load_ours, load_safe
from monitor.metrics import MAX_STEPS, conformal_tau, peaks, roc_auc
from monitor.model import Probe
from monitor.probe import HALVES

N_CALIBRATION = 8  # of the 25 initial states in a half
ALPHA_LOW, ALPHA_HIGH = 0.30, 0.05
EPOCHS = 80


def split(half):
    """(fitting, calibration) initial states, the same for every task."""
    order = np.random.default_rng(0).permutation(list(HALVES[half]))
    return sorted(order[N_CALIBRATION:].tolist()), sorted(order[:N_CALIBRATION].tolist())


def having(episodes, inits):
    return [e for e in episodes if e.init in set(inits)]


def fit_projection(model, episodes, device):
    """Set the probe's first layer to standardization and whitened principal components."""
    x = torch.from_numpy(np.concatenate([e.x[::4] for e in episodes]).astype(np.float32)).to(device)
    mean, std = x.mean(0), x.std(0) + 1e-3
    z = (x - mean) / std
    _, _, axes = torch.pca_lowrank(z, model.project.out_features, center=False, niter=3)
    weight = (axes / (z @ axes).std(0)).T / std
    model.project.weight.copy_(weight)
    model.project.bias.copy_(-weight @ mean)


def fit(episodes, device, epochs=EPOCHS, components=64):
    torch.manual_seed(0)
    model = Probe(episodes[0].x.shape[1], components).to(device)
    with torch.no_grad():
        fit_projection(model, episodes, device)
        inputs = [model.project(torch.from_numpy(e.x).to(device).float()) for e in episodes]
    x = nn.utils.rnn.pad_sequence(inputs, batch_first=True)
    lengths = torch.tensor([len(i) for i in inputs], device=device)
    mask = (torch.arange(x.shape[1], device=device) < lengths[:, None]).float()
    failed = torch.tensor([not e.success for e in episodes], dtype=torch.float32, device=device)
    share = failed.mean()
    weight = torch.where(failed == 1, 0.5 / share, 0.5 / (1 - share))
    optimizer = torch.optim.AdamW(model.mlp.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(epochs):
        for i in torch.randperm(len(x), device=device).split(32):
            logits = model.mlp(x[i]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, failed[i, None].expand_as(logits), reduction="none")
            loss = (weight[i] * (loss * mask[i]).sum(1) / lengths[i]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def score_all(model, episodes):
    device = next(model.parameters()).device
    xs = (torch.from_numpy(e.x).to(device).float()[None] for e in episodes)
    return [torch.sigmoid(model(x)[0][0]).cpu().numpy() for x in xs]


def auc(scores, episodes, first=None):
    return roc_auc(peaks(scores, first), [not e.success for e in episodes])


def thresholds(scores, episodes):
    success = peaks([s for s, e in zip(scores, episodes) if e.success])
    return dict(tau_low=conformal_tau(success, ALPHA_LOW), tau_high=conformal_tau(success, ALPHA_HIGH))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--safe", help="SAFE's LIBERO-10 folder, 2025_01_09 in its archive")
    source.add_argument("--rollouts", help="folder that holds our open_loop/")
    p.add_argument("--probes", type=Path, required=True, help="where to write the probes and thresholds")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    episodes = load_safe(args.safe) if args.safe else load_ours(args.rollouts)
    if len({(e.task, e.init) for e in episodes}) != len(episodes) or not episodes:
        p.error("found no episodes, or several for the same task and initial state")
    print(f"{len(episodes)} episodes, {sum(not e.success for e in episodes)} failed, "
          f"tasks {sorted({e.task for e in episodes})}")
    args.probes.mkdir(parents=True, exist_ok=True)
    taus = {}
    for name, other in (("a", "b"), ("b", "a")):
        fitting, calibration = split(name)
        print(f"probe {name}")
        model = fit(having(episodes, fitting), device)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.probes / f"probe_{name}.pt")
        held = having(episodes, calibration)
        taus[name] = thresholds(score_all(model, held), held)
        test = having(episodes, HALVES[other])
        scores = score_all(model, test)
        print(f"  {taus[name]}\n  ROC-AUC on the other half: " + ", ".join(
            f"{auc(scores, test, first):.3f} (first {first} steps)" for first in (130, 260, 390, 520)), flush=True)
    (args.probes / "thresholds.json").write_text(json.dumps(taus, indent=1))


if __name__ == "__main__":
    main()
