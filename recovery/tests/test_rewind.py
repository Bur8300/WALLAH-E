import numpy as np
import pytest

from recovery.controller import CLOSE, OPEN, RecoveringPolicy, RecoveryConfig
from recovery.rewind import MIN_DISTANCE, make_rewind, rewind_fixed

CFG = RecoveryConfig()
DOWN = np.array([1.0, 0, 0, 0])
NO_OFFSET = np.zeros(3)
TAU = 0.5
rewind = make_rewind(TAU)
BOTH = pytest.mark.parametrize("function", [rewind, rewind_fixed])


def path(xs, scores=0.0, grippers=OPEN):
    """Rows along x, in metres."""
    n = len(xs)
    return [dict(pos=np.array([x, 0, 1.0]), quat=DOWN, gripper=g, score=s)
            for x, s, g in zip(xs, np.broadcast_to(scores, n), np.broadcast_to(grippers, n))]


def run(function, rows, offset=NO_OFFSET, mode="no_progress"):
    return function(rows, {"robot0_eef_pos": rows[-1]["pos"].copy()}, offset, CFG, mode)


def moving(n, step=0.01):
    return step * np.arange(n)


def stall(before, still, jitter=0.0):
    """Moves 1 cm per step, then stands still, going back and forth by `jitter`."""
    xs = moving(before)
    return np.concatenate((xs, xs[-1] + jitter * (np.arange(still) % 2)))


def end_x(moves):
    return moves[-1].pos[0]


# --- where to go ---

def test_returns_to_the_last_step_of_the_latest_safe_run():
    scores = np.ones(60)
    scores[10:15] = scores[30:36] = 0  # two safe runs
    scores[45:49] = 0                  # too short to count
    assert end_x(run(rewind, path(moving(60), scores))) == pytest.approx(0.35)


def test_a_safe_step_too_close_to_the_arm_is_skipped():
    assert end_x(run(rewind, path(moving(60)))) == pytest.approx(0.59 - MIN_DISTANCE, abs=0.011)


def test_a_score_at_the_threshold_is_not_safe():
    assert end_x(run(rewind, path(moving(60), TAU))) == 0


def test_without_a_safe_step_it_returns_to_the_oldest_pose():
    assert end_x(run(rewind, path(0.2 + moving(60), 1.0))) == pytest.approx(0.2)


def test_fixed_goes_back_30_steps_whatever_the_scores():
    assert end_x(run(rewind_fixed, path(moving(60), 1.0))) == pytest.approx(0.29)


def test_fixed_goes_further_back_if_30_slow_steps_end_too_close():
    assert end_x(run(rewind_fixed, path(moving(100, 0.0012)))) <= 99 * 0.0012 - MIN_DISTANCE


@BOTH
@pytest.mark.parametrize("jitter", [0, 0.002, 0.004])
def test_leaves_a_stall(function, jitter):
    xs = stall(40, 60, jitter)
    assert end_x(run(function, path(xs))) <= xs[-1] - MIN_DISTANCE + 1e-9


def test_fixed_does_not_count_the_steps_of_a_stall():
    # 39 -> 9 by moving steps; the window blurs the start of the stall by a few.
    assert end_x(run(rewind_fixed, path(stall(40, 60, 0.002)))) == pytest.approx(0.09, abs=0.05)


@BOTH
def test_after_a_stall_from_the_start_only_the_offset_moves_the_arm(function):
    offset = np.array([0.015, -0.01, 0])
    moves = run(function, path(np.zeros(100)), offset)
    np.testing.assert_allclose(moves[-1].pos, [0.015, -0.01, 1.0])
    assert all(np.allclose(m.pos, [0, 0, 1.0]) for m in moves[:-1])


@BOTH
@pytest.mark.parametrize("n", [1, 2, 4, 7])
def test_a_very_short_buffer_returns_to_its_oldest_pose(function, n):
    assert end_x(run(function, path(0.3 + moving(n)))) == pytest.approx(0.3)


# --- how to get there ---

@BOTH
def test_follows_the_path_backwards_with_the_offset_only_at_the_end(function):
    offset = np.array([0, 0.02, 0])
    moves = run(function, path(moving(60), 1.0), offset)
    xs = [m.pos[0] for m in moves]
    assert xs == sorted(xs, reverse=True) and len(moves) > 5
    assert max(-np.diff(xs)) <= 0.05 + 1e-9
    assert [m.pos[1] for m in moves] == [0] * (len(moves) - 1) + [0.02]
    assert {m.max_steps for m in moves} == {10}


# --- gripper ---

@BOTH
def test_opens_first_when_it_rewinds_past_the_grasp(function):
    opening, *rest = run(function, path(moving(60), 1.0, [OPEN] * 40 + [CLOSE] * 20))
    assert opening.pos is None and opening.max_steps == CFG.open_steps
    assert {m.gripper for m in [opening, *rest]} == {OPEN}


@BOTH
def test_keeps_holding_when_the_grasp_was_earlier(function):
    moves = run(function, path(moving(90), np.r_[np.zeros(40), np.ones(50)], [OPEN] * 10 + [CLOSE] * 80))
    assert all(m.pos is not None and m.gripper == CLOSE for m in moves)


@BOTH
def test_stays_open_when_it_rewinds_past_a_release(function):
    moves = run(function, path(moving(60), 1.0, [CLOSE] * 40 + [OPEN] * 20))
    assert all(m.pos is not None and m.gripper == OPEN for m in moves)


@BOTH
def test_opens_after_a_drop_even_if_it_does_not_reach_the_grasp(function):
    moves = run(function, path(moving(60), 0.0, CLOSE), mode="object_drop")
    assert moves[0].pos is None and {m.gripper for m in moves} == {OPEN}


# --- inside the controller ---

@BOTH
def test_the_controller_gets_the_arm_out_of_a_stall(function):
    pos, steps = np.array([0.0, 0, 1.0]), 0

    def policy(obs, instruction):  # moves for 40 steps, then stands still
        return np.array([0.5 * (steps < 40), 0, 0, 0, 0, 0, OPEN]), np.zeros((7, 4))

    def monitor(features, obs, can_alarm):
        return 0.0, "no_progress" if can_alarm and steps == 99 else None

    recovering = RecoveringPolicy(policy, monitor, "task", np.random.default_rng(0), rewind=function, generic=True)
    for steps in range(150):
        action, _ = recovering({"robot0_eef_pos": pos.copy(), "robot0_eef_quat": DOWN,
                                "robot0_gripper_qpos": np.array([0.04, -0.04])})
        if steps == 99:
            stalled_at = pos.copy()
        pos = pos + 0.02 * action[:3]
    (event,) = recovering.events
    assert event["end"] - event["start"] < 50
    assert np.linalg.norm(pos - stalled_at) > MIN_DISTANCE - 0.03
