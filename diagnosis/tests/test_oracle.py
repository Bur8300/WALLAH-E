from collections import deque

import numpy as np
import pytest

from diagnosis.labeler import Facts, Rules
from diagnosis.oracle import FAILING, SAFE, Oracle, true_sub_instruction
from recovery.controller import RecoveryConfig

R = Rules()


def run(plan, steps, can_alarm=lambda t: True):
    """plan(t) -> (closing, grasped object or None, eef). Returns (outputs, rows)."""
    now, rows, out = {}, deque(maxlen=RecoveryConfig().buffer_steps), []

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
    assert len(out) - 1 == 20 + 60


def test_steps_since_the_failure_began_are_marked_unsafe():
    _, rows = run(lambda t: (t >= 20, None, moving(t)), 100)
    assert [r["t"] for r in rows if r["score"] == SAFE] == list(range(20))


def test_no_alarm_if_the_policy_grasps_again_in_time():
    regrasp = 20 + R.close_steps + 5
    out, _ = run(lambda t: (t >= 20, "soup" if t >= regrasp else None, moving(t)), 100)
    assert all(mode is None for _, mode in out)


def test_no_progress_leaves_steps_to_rewind_to():
    out, rows = run(lambda t: (False, None, moving(min(t, 150))), 250)
    assert out[-1][1] == "no_progress"
    assert sum(r["score"] == SAFE for r in rows) >= 30


def test_an_alarm_waits_until_recovery_is_allowed():
    out, _ = run(lambda t: (t >= 20, None, moving(t)), 100, can_alarm=lambda t: t >= 90)
    assert len(out) - 1 == 90 and out[-1][1] == "grasp_miss"


def test_a_contact_flicker_does_not_cancel_a_wrong_object():
    def facts():
        z = 0.01 * max(0, now["t"] - 10)
        held = now["t"] >= 5 and now["t"] != 16  # one step without contact during the grace period
        at = np.array([0.0, 0, z])
        return Facts(at, now["t"] >= 3, {"milk": at, "soup": np.ones(3)},
                     frozenset(["milk"] if held else []), {"soup": False})

    now, out = {}, []
    oracle = Oracle(facts, deque())
    for now["t"] in range(100):
        out.append(oracle(None, None)[1])
    assert "wrong_object" in out


BOWL = "put the black bowl in the bottom drawer of the cabinet and close it"
CHEESE = "put both the cream cheese box and the butter in the basket"


@pytest.mark.parametrize("instruction, done, prompt", [
    (CHEESE, [False, False], "pick up the cream cheese box and put it in the basket"),
    (CHEESE, [True, False], None),  # OpenVLA did not follow the prompt for the butter
    (CHEESE, [True, True], None),
    ("put both moka pots on the stove", [False, False, True], None),
])
def test_the_sub_goal_comes_from_the_true_goal_state(instruction, done, prompt):
    assert true_sub_instruction(instruction, lambda: done)("wrong_placement", None) == prompt


@pytest.mark.parametrize("done, index", [([False, False], 0), ([False, True], 1), ([True, True], None)])
def test_the_bowl_goes_in_before_the_drawer_closes(monkeypatch, done, index):
    # LIBERO lists the drawer first.
    monkeypatch.setattr("diagnosis.oracle.sub_prompt", lambda instruction, i: i)
    assert true_sub_instruction(BOWL, lambda: done)("wrong_placement", None) == index
