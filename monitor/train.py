"""Train and calibrate the two M1 probes.

    python -m monitor.train --safe /content/safe_data/2025_01_09 --probes <folder>
    python -m monitor.train --rollouts /content/drive/MyDrive/wallah-e --probes <folder>

Loss and optimizer follow SAFE's LSTM: every step gets its episode's outcome as
label, episodes count equally, classes are balanced, weights are L2-penalized.
Each probe sees one half of the initial states: most for fitting, the rest only
for the thresholds. Learning rate and penalty are picked by cross-validation
within the fitting part.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from monitor.data import load_ours, load_safe
from monitor.metrics import MAX_STEPS, conformal_tau, peaks, roc_auc
from monitor.model import Probe
from monitor.probe import HALVES

N_CALIBRATION = 8  # of the 25 initial states in a half
ALPHA_LOW, ALPHA_HIGH = 0.30, 0.05
GRID = dict(lr=(3e-4, 1e-3), penalty=(1e-3, 1e-2, 1e-1))
FOLDS = 3


def split(half):
    """(fitting, calibration) initial states, the same for every task."""
    order = np.random.default_rng(0).permutation(list(HALVES[half]))
    return sorted(order[N_CALIBRATION:].tolist()), sorted(order[:N_CALIBRATION].tolist())


def having(episodes, inits):
    return [e for e in episodes if e.init in set(inits)]


def pad(episodes, device):
    x = torch.zeros(len(episodes), max(len(e.x) for e in episodes), episodes[0].x.shape[1], dtype=torch.float16)
    mask = torch.zeros(x.shape[:2])
    for i, e in enumerate(episodes):
        x[i, :len(e.x)], mask[i, :len(e.x)] = torch.from_numpy(e.x), 1
    failed = torch.tensor([not e.success for e in episodes], dtype=torch.float32)
    return x.to(device), mask.to(device), failed.to(device)


def fit(episodes, lr, penalty, epochs, device, batch=64, hidden=256):
    torch.manual_seed(0)
    x, mask, failed = pad(episodes, device)
    n, share = len(failed), failed.mean()
    weight = torch.where(failed == 1, 1 / (share + 1 / n), 1 / (1 - share + 1 / n))
    model = Probe(x.shape[-1], hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for i in torch.randperm(n, device=device).split(batch):
            steps = int(mask[i].sum(1).max())
            m = mask[i, :steps]
            logits, _ = model(x[i, :steps].float())
            loss = F.binary_cross_entropy_with_logits(logits, failed[i, None].expand_as(logits), reduction="none")
            loss = (weight[i] * (loss * m).sum(1) / m.sum(1)).mean()
            loss = loss + penalty * sum((p ** 2).sum() for name, p in model.named_parameters() if "weight" in name)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def score_all(model, episodes):
    device = next(model.parameters()).device
    return [torch.sigmoid(model(torch.from_numpy(e.x).to(device).float()[None])[0][0]).cpu().numpy() for e in episodes]


def auc(scores, episodes, first=None):
    return roc_auc(peaks(scores, first), [not e.success for e in episodes])


def cross_validate(episodes, inits, epochs, device):
    """Best (lr, penalty) by mean ROC-AUC over folds of initial states."""
    results = {}
    for lr, penalty in itertools.product(*GRID.values()):
        aucs = []
        for k in range(FOLDS):
            test = inits[k::FOLDS]
            model = fit(having(episodes, set(inits) - set(test)), lr, penalty, epochs, device)
            held = having(episodes, test)
            # Half time as well as the end, because failed episodes are always the longest.
            scores = score_all(model, held)
            aucs.append((auc(scores, held) + auc(scores, held, MAX_STEPS // 2)) / 2)
        results[lr, penalty] = float(np.mean(aucs))
        print(f"  lr={lr:g} penalty={penalty:g}: {results[lr, penalty]:.3f}", flush=True)
    return max(results, key=results.get)


def thresholds(scores, episodes):
    success = peaks([s for s, e in zip(scores, episodes) if e.success])
    return dict(tau_low=conformal_tau(success, ALPHA_LOW), tau_high=conformal_tau(success, ALPHA_HIGH))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--safe", help="SAFE's LIBERO-10 folder, 2025_01_09 in its archive")
    source.add_argument("--rollouts", help="folder that holds our open_loop/")
    p.add_argument("--probes", type=Path, required=True, help="where to write the probes and thresholds")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--fixed", type=float, nargs=2, metavar=("LR", "PENALTY"),
                   help="use these and skip the cross-validation, which takes 18 of every 19 fits")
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
        lr, penalty = args.fixed or cross_validate(having(episodes, fitting), fitting, args.epochs, device)
        model = fit(having(episodes, fitting), lr, penalty, args.epochs, device)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.probes / f"probe_{name}.pt")
        held = having(episodes, calibration)
        taus[name] = dict(thresholds(score_all(model, held), held), lr=lr, penalty=penalty)
        test = having(episodes, HALVES[other])
        scores = score_all(model, test)
        print(f"  {taus[name]}\n  ROC-AUC on the other half: " + ", ".join(
            f"{auc(scores, test, first):.3f} (first {first} steps)" for first in (130, 260, 390, 520)), flush=True)
    (args.probes / "thresholds.json").write_text(json.dumps(taus, indent=1))


if __name__ == "__main__":
    main()
