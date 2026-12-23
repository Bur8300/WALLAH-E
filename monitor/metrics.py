"""Numbers for judging a failure score. Scores are one 1-d array per episode."""
import math

import numpy as np

MAX_STEPS = 520


def peaks(scores, first=None):
    """Highest score of each episode, optionally of its first steps only."""
    return np.array([s[:first].max() for s in scores])


def roc_auc(values, positive):
    """Chance that a random positive outranks a random negative; ties count half."""
    values, positive = np.asarray(values, float), np.asarray(positive, bool)
    pos, neg = values[positive], values[~positive]
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def conformal_tau(success_peaks, alpha):
    """At most a share alpha of new successful episodes should peak above this."""
    n = len(success_peaks)
    k = math.ceil(round((n + 1) * (1 - alpha), 9))
    if k > n:
        raise ValueError(f"{n} successful episodes are too few for alpha={alpha}")
    return float(np.sort(success_peaks)[k - 1])


def first_above(scores, tau):
    """Step of each episode's first alarm, None without one."""
    return [int(np.argmax(s > tau)) if (s > tau).any() else None for s in scores]


def alarm_stats(alarms, failed):
    """alarms: first alarm step or None per episode."""
    failed = np.asarray(failed, bool)
    hit = np.array([a is not None for a in alarms])
    tp, fp, fn = (hit & failed).sum(), (hit & ~failed).sum(), (~hit & failed).sum()
    steps = [a for a, f in zip(alarms, failed) if f and a is not None]
    return dict(caught=int(tp), failures=int(failed.sum()), false_alarms=int(fp), successes=int((~failed).sum()),
                f1=float(2 * tp / max(1, 2 * tp + fp + fn)), median_step=float(np.median(steps)) if steps else None)


def arm_stopped(eef_pos, steps=60, limit=0.01):
    """The simple check to beat: first step at which the arm stayed within `limit` for `steps` steps."""
    for t in range(steps, len(eef_pos)):
        if np.ptp(eef_pos[t - steps:t + 1], axis=0).max() <= limit:
            return t
    return None


def m2_calls(scores, tau_low, tau_high, query_gap=10):
    """Calls recovery.cascade.Cascade makes up to its first certain alarm, if M2 never reports a failure."""
    calls, since = 0, query_gap
    for s in scores:
        since += 1
        if s > tau_high:
            return calls + 1
        if s >= tau_low and since >= query_gap:
            calls, since = calls + 1, 0
    return calls
