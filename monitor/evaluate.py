"""Offline results for M1, separately for each probe on the initial states it never saw.

    python -m monitor.evaluate --out /content/drive/MyDrive/wallah-e --probes <folder>
    python -m monitor.evaluate --safe /content/safe_data/2025_01_09 --probes <folder>

The probes' scores are not on the same scale, so they are never ranked together and
a threshold is only used on the probe it came from. With --out, also saves the scores
to <out>/m1_scores/open_loop/seed7/task04/init012.npz.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from monitor.data import load_ours, load_safe
from monitor.metrics import MAX_STEPS, alarm_stats, arm_stopped, conformal_tau, first_above, m2_calls, peaks, roc_auc
from monitor.model import load_model
from monitor.probe import HALVES, Score, held_out
from monitor.train import having, score_all, split
from recovery.controller import RecoveryConfig
from recovery.rewind import last_safe
from rollouts.store import _write_atomic, parse_ranges

QUERY_GAP = 10  # always-on M2 is taken to run this often


def auc_by_time(scores, failed):
    """ROC-AUC on the first steps of all episodes, and of only those still running then.

    Failed episodes always run to the end, so the second one does not reward length.
    """
    result = {}
    for first in (MAX_STEPS // 4, MAX_STEPS // 2, 3 * MAX_STEPS // 4, MAX_STEPS):
        running = [i for i, s in enumerate(scores) if len(s) >= first]
        result[first] = dict(all=roc_auc(peaks(scores, first), failed), still_running=roc_auc(
            peaks([scores[i] for i in running], first), [failed[i] for i in running]) if running else None,
            n_still_running=len(running))
    return result


def matched(scores, failed, false_alarms):
    """Alarms of M1 at the threshold that flags this many successful episodes, or fewer in case of ties."""
    ranked = np.sort(peaks([s for s, f in zip(scores, failed) if not f]))[::-1]
    return first_above(scores, ranked[false_alarms] if false_alarms < len(ranked) else -np.inf)


def band_sweep(scores, failed, calibration, alphas_low=(0.5, 0.4, 0.3, 0.2, 0.1), alphas_high=(0.1, 0.05)):
    """Alarms, and M2's calls as a share of always-on M2's, for each band.

    calibration: this probe's peaks on successful episodes set apart for thresholds.
    Bands that these are too few for are left out.
    """
    always = sum(int(np.ceil(len(s) / QUERY_GAP)) for s in scores)
    rows = []
    for low in alphas_low:
        for high in alphas_high:
            try:
                tau_low, tau_high = conformal_tau(calibration, low), conformal_tau(calibration, high)
            except ValueError:
                continue
            if high >= low:
                continue
            calls = sum(m2_calls(s, tau_low, tau_high, QUERY_GAP) for s in scores)
            rows.append(dict(alpha_low=low, alpha_high=high, tau_low=tau_low, tau_high=tau_high,
                             m2_share=calls / always, **alarm_stats(first_above(scores, tau_high), failed)))
    return rows


def rewind_targets(scores, eef_pos, tau_low, tau_high):
    """Where backtrack would go at each episode's first alarm: how often no safe step is left in the buffer."""
    steps, distances, none, too_close = [], [], 0, 0
    alarms = first_above(scores, tau_high)
    for s, pos, t in zip(scores, eef_pos, alarms):
        if t is None:
            continue
        start = max(0, t + 1 - RecoveryConfig().buffer_steps)
        rows = [dict(pos=p, score=x) for p, x in zip(pos[start:t + 1], s[start:t + 1])]
        target = last_safe(rows, {"robot0_eef_pos": pos[t]}, tau_low)
        if target is None:
            none += 1
            # A far-away arm makes every row eligible, which leaves only the scores.
            too_close += last_safe(rows, {"robot0_eef_pos": pos[t] + 100}, tau_low) is not None
            target = 0
        steps.append(len(rows) - 1 - target)
        distances.append(100 * float(np.linalg.norm(rows[target]["pos"] - pos[t])))
    return dict(alarms=len(steps), no_safe_step=none, of_these_safe_but_too_close=too_close,
                median_steps_back=float(np.median(steps)) if steps else None,
                median_cm_back=float(np.median(distances)) if steps else None)


def evaluate(name, model, episodes, taus):
    """Everything about one probe. Returns (results, the unseen episodes, their scores)."""
    unseen = [e for e in episodes if held_out(e.init) == name]
    calibration = [e for e in having(episodes, split(name)[1]) if e.success]
    scores, failed = score_all(model, unseen), [not e.success for e in unseen]
    result = dict(episodes=len(unseen), failed=sum(failed), roc_auc=auc_by_time(scores, failed))
    result["roc_auc_by_task"] = {t: roc_auc(peaks([s for s, e in zip(scores, unseen) if e.task == t]),
                                            [not e.success for e in unseen if e.task == t])
                                 for t in sorted({e.task for e in unseen})}
    for k in ("tau_low", "tau_high"):
        result[k] = dict(value=taus[k], **alarm_stats(first_above(scores, taus[k]), failed))
    if all(e.eef_pos is not None for e in unseen):
        simple = alarm_stats([arm_stopped(e.eef_pos) for e in unseen], failed)
        result["arm_stopped"] = simple
        result["m1_same_false_alarms"] = alarm_stats(matched(scores, failed, simple["false_alarms"]), failed)
        for label, want in (("failed", True), ("successful", False)):
            some = [i for i, f in enumerate(failed) if f == want]
            result[f"rewind_targets_{label}"] = rewind_targets(
                [scores[i] for i in some], [unseen[i].eef_pos for i in some], taus["tau_low"], taus["tau_high"])
    # The probe never fitted these initial states either, and they are not in `unseen`.
    result["calibration_successes"] = len(calibration)
    result["band_sweep"] = band_sweep(scores, failed, peaks(score_all(model, calibration))) if calibration else []
    return result, unseen, scores


def latency(checkpoint, episode):
    """ms per step, and the largest difference from scoring the whole episode at once."""
    score, x = Score(checkpoint), np.repeat(episode.x[:, None], 7, axis=1)
    batch = score_all(score.model, [episode])[0]
    score(x[0])  # warm-up
    score.reset()
    start = time.time()
    steps = np.array([score(row) for row in x])
    return dict(ms_per_step=1000 * (time.time() - start) / len(steps), largest_difference=float(np.abs(steps - batch).max()))


def show(value, key="", depth=0):
    pad = "  " * depth
    if isinstance(value, dict) and any(isinstance(v, (dict, list)) for v in value.values()):
        print(f"{pad}{key}:")
        for k, v in value.items():
            show(v, k, depth + 1)
    elif isinstance(value, list):
        print(f"{pad}{key}:")
        for row in value:
            show(row, "-", depth + 1)
    else:
        def short(v):
            return f"{v:.3f}" if isinstance(v, float) else str(v)
        print(f"{pad}{key}: " + (", ".join(f"{k}={short(v)}" for k, v in value.items())
                                  if isinstance(value, dict) else short(value)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--out", type=Path, help="folder that holds our open_loop/")
    source.add_argument("--safe", help="SAFE's LIBERO-10 folder, 2025_01_09 in its archive")
    p.add_argument("--probes", type=Path, required=True)
    p.add_argument("--tasks", type=parse_ranges, default="0-9")
    p.add_argument("--results", type=Path, help="also write everything to this .json file")
    args = p.parse_args()

    episodes = load_safe(args.safe) if args.safe else load_ours(args.out)
    episodes = [e for e in episodes if e.task in args.tasks]
    if not episodes:
        p.error("found no episodes")
    taus, results = json.loads((args.probes / "thresholds.json").read_text()), {}
    for name in HALVES:
        checkpoint = args.probes / f"probe_{name}.pt"
        results[name], unseen, scores = evaluate(name, load_model(checkpoint), episodes, taus[name])
        if unseen:
            results[name]["latency"] = latency(checkpoint, unseen[0])
        for e, s in zip(unseen, scores):
            if args.out:
                t = {k: taus[name][k] for k in ("tau_low", "tau_high")}
                _write_atomic(args.out / "m1_scores" / "open_loop" / f"{e.path}.npz",
                              lambda f: np.savez(f, scores=s, **t))
        show(results[name], f"probe {name}")
    if args.results:
        _write_atomic(args.results, lambda f: f.write(json.dumps(results, indent=1).encode()))


if __name__ == "__main__":
    main()
