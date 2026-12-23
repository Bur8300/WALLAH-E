import numpy as np
import pytest

from monitor.sensors import FAILING, SAFE, Sensors
from recovery.controller import CLOSE, OPEN

HOLDING, EMPTY, WIDE = 0.004, 0.001, 0.08


def run(steps, score=None, tau_high=None, monitor=None):
    """steps: (arm x, gripper command, finger width, can_alarm) each. Returns modes, and the buffered rows."""
    rows, command = [], [OPEN]
    monitor = Sensors(lambda: command[0], rows, score=score, tau_high=tau_high)
    modes = []
    for x, command[0], width, can_alarm in steps:
        s, mode = monitor(None, {"robot0_eef_pos": np.array([x, 0, 0]),
                                 "robot0_gripper_qpos": np.array([width / 2, -width / 2])}, can_alarm)
        rows.append({"score": s})
        modes.append(mode)
    return modes, rows, monitor


def moving(n, gripper=OPEN, width=WIDE, start=0.0, can_alarm=True):
    return [(start + 0.01 * i, gripper, width, can_alarm) for i in range(n)]


def still(n, can_alarm=True):
    return [(0.0, OPEN, WIDE, can_alarm)] * n


def test_a_moving_arm_is_fine():
    modes, rows, _ = run(moving(300))
    assert set(modes) == {None} and {r["score"] for r in rows} == {SAFE}


def test_a_stopped_arm_is_no_progress_and_its_steps_become_unsafe():
    modes, rows, _ = run(moving(30, start=-0.5) + still(61))
    assert modes.index("no_progress") == len(modes) - 1
    assert [r["score"] for r in rows[:30]] == [SAFE] * 30
    assert {r["score"] for r in rows[31:]} == {FAILING}


def test_an_empty_gripper_is_a_missed_grasp_after_the_grace_period():
    modes, _, _ = run(moving(10) + moving(80, CLOSE, EMPTY))
    assert modes.index("grasp_miss") == 10 + 60


def test_a_thin_object_counts_as_held():
    assert set(run(moving(200, CLOSE, HOLDING))[0]) == {None}


def test_no_alarm_if_the_policy_grasps_again_in_time():
    steps = moving(25, CLOSE, EMPTY) + moving(5) + moving(150, CLOSE, HOLDING)
    assert set(run(steps)[0]) == {None}


def test_reopening_without_a_grasp_does_not_hide_the_miss():
    assert "grasp_miss" in run(moving(25, CLOSE, EMPTY) + moving(60))[0]


def test_an_alarm_waits_for_the_cooldown():
    modes, _, _ = run(still(70, can_alarm=False) + still(1))
    assert modes == [None] * 70 + ["no_progress"]


def test_reset_forgets_the_failure_and_resets_m1():
    class Score:
        resets = 0

        def __call__(self, features):
            return 0.0

        def reset(self):
            self.resets += 1

    score = Score()
    _, _, monitor = run(moving(25, CLOSE, EMPTY), score, 0.9)
    monitor.reset()
    assert (monitor.missed_at, monitor.closed_at, len(monitor.poses), score.resets) == (None, None, 0, 1)


@pytest.mark.parametrize("m1, expected", [(0.95, "undiagnosed"), (0.5, None)])
def test_m1_alarms_only_above_its_threshold(m1, expected):
    modes, rows, _ = run(moving(5), lambda features: m1, 0.9)
    assert modes == [expected] * 5 and {r["score"] for r in rows} == {m1}


def test_the_sensors_name_the_failure_even_if_m1_alarms_too():
    assert run(still(61, can_alarm=False)[:-1] + still(1), lambda features: 1.0, 0.9)[0][-1] == "no_progress"
