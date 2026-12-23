"""Offline results for M1 on our open-loop episodes, always with the held-out probe.

    python -m monitor.evaluate --out /content/drive/MyDrive/wallah-e --probes <folder>

Also saves the scores to <out>/m1_scores/open_loop/seed7/task04/init012.npz.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from monitor.data import load_ours
from monitor.metrics import MAX_STEPS, alarm_stats, arm_stopped, conformal_tau, first_above, m2_calls, peaks, roc_auc
from monitor.model import load_model
from monitor.probe import HALVES, Score, held_out
from monitor.train import score_all
from rollouts.store import _write_atomic, parse_ranges

QUERY_GAP = 10  # always-on M2 is taken to run this often


def matched(scores, failed, false_alarms):
    """Alarms of M1 at the threshold that flags this many successful episodes, or fewer in case of ties."""
    ranked = np.sort(peaks([s for s, f in zip(scores, failed) if not f]))[::-1]
    return first_above(scores, ranked[false_alarms] if false_alarms < len(ranked) else -np.inf)


def band_sweep(scores, inits, failed, alphas_low=(0.5, 0.4, 0.3, 0.2, 0.1), alphas_high=(0.1, 0.05)):
    """Share of always-on M2's calls for each band. Thresholds for one half come from the other."""
    success = peaks(scores)
    groups = {n: np.array([held_out(i) == n for i in inits]) for n in HALVES}
    always = sum(int(np.ceil(len(s) / QUERY_GAP)) for s in scores)
    rows = []
    for low in alphas_low:
        for high in alphas_high:
            if high >= low:
                continue
            calls, alarms = 0, [None] * len(scores)
            for name, mine in groups.items():
                base = success[~mine & ~np.array(failed)]
                tau_low, tau_high = conformal_tau(base, low), conformal_tau(base, high)
                for i in np.flatnonzero(mine):
                    calls += m2_calls(scores[i], tau_low, tau_high, QUERY_GAP)
                    alarms[i] = first_above([scores[i]], tau_high)[0]
            rows.append(dict(alpha_low=low, alpha_high=high, m2_share=calls / always, **alarm_stats(alarms, failed)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--probes", type=Path, required=True)
    p.add_argument("--tasks", type=parse_ranges, default="0-9")
    args = p.parse_args()

    episodes = load_ours(args.out, tasks=args.tasks)
    failed = [not e.success for e in episodes]
    taus = json.loads((args.probes / "thresholds.json").read_text())
    models = {n: load_model(args.probes / f"probe_{n}.pt") for n in HALVES}
    scores, alarms = [], []
    for e in episodes:
        name = held_out(e.init)
        s = score_all(models[name], [e])[0]
        t = {k: taus[name][k] for k in ("tau_low", "tau_high")}
        _write_atomic(args.out / "m1_scores" / "open_loop" / f"{e.path}.npz", lambda f: np.savez(f, scores=s, **t))
        scores.append(s)
        alarms.append(first_above([s], t["tau_high"])[0])

    print(f"{len(episodes)} episodes, {sum(failed)} failed")
    for first in (MAX_STEPS // 4, MAX_STEPS // 2, 3 * MAX_STEPS // 4, MAX_STEPS):
        print(f"ROC-AUC, first {first} steps: {roc_auc(peaks(scores, first), failed):.3f}")
    simple = [arm_stopped(e.eef_pos) for e in episodes]
    simple_stats = alarm_stats(simple, failed)
    print("M1 at tau_high:      ", alarm_stats(alarms, failed))
    print("arm stopped:         ", simple_stats)
    print("M1, same false alarms:", alarm_stats(matched(scores, failed, simple_stats["false_alarms"]), failed))
    for row in band_sweep(scores, [e.init for e in episodes], failed):
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})

    e = episodes[0]
    score, x = Score(args.probes / f"probe_{held_out(e.init)}.pt"), np.repeat(e.x[:, None], 7, axis=1)
    start = time.time()
    steps = [score(row) for row in x]
    print(f"{1000 * (time.time() - start) / len(steps):.2f} ms per step; "
          f"largest difference from the batch scores {np.abs(np.array(steps) - scores[0]).max():.1e}")


if __name__ == "__main__":
    main()
