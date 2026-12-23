from collections import deque

import numpy as np

from diagnosis.labeler import Facts, Rules
from diagnosis.oracle import FAILING, SAFE, Oracle

R = Rules()


def run(plan, steps, can_alarm=lambda t: True):
    """plan(t) -> (closing, grasped object or None, eef). Returns (outputs, rows)."""
    now, rows, out = {}, deque(maxlen=60), []

    def facts():
        closing, held, eef = plan(now["t"])
        return Facts(eef, closing, {"soup": np.zeros(3)}, frozenset([held] if held else []), {"soup": False})

    oracle = Oracle(facts, rows)
    for now["t"] in range(steps):
        score, mode = oracle(None, None, can_alarm(now["t"]))
        rows.append({"score": score, "t": now["t"]})
        out.append((score, mode))
        if mode:
            break
    return out, list(rows)


def moving(t):
    return np.array([0.02 * np.sin(t), 0, 0])


def test_alarms_with_the_mode_after_the_grace_period():
    out, _ = run(lambda t: (t >= 20, None, moving(t)), 100)
    assert out[-1] == (FAILING, "grasp_miss")
    assert len(out) - 1 == 20 + R.close_steps + 10


def test_steps_since_the_failure_began_are_marked_unsafe():
    _, rows = run(lambda t: (t >= 20, None, moving(t)), 100)
    assert [r["t"] for r in rows if r["score"] == SAFE] == list(range(20))


def test_no_alarm_if_the_policy_grasps_again_in_time():
    regrasp = 20 + R.close_steps + 5
    out, _ = run(lambda t: (t >= 20, "soup" if t >= regrasp else None, moving(t)), 100)
    assert all(mode is None for _, mode in out)


def test_no_progress_leaves_steps_to_rewind_to():
    out, rows = run(lambda t: (False, None, moving(min(t, 50))), 200)
    assert out[-1][1] == "no_progress"
    assert sum(r["score"] == SAFE for r in rows) >= 5


def test_an_alarm_waits_until_recovery_is_allowed():
    out, _ = run(lambda t: (t >= 20, None, moving(t)), 100, can_alarm=lambda t: t >= 70)
    assert len(out) - 1 == 70 and out[-1][1] == "grasp_miss"
