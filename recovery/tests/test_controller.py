import numpy as np
import pytest

from recovery.controller import (
    CLOSE, OPEN, Move, RecoveryConfig, RecoveringPolicy, re_approach, release_and_retract, servo)

DOWN = np.array([1.0, 0, 0, 0])
CFG = RecoveryConfig()


class Arm:
    """Moves a fixed share of each commanded delta, like a soft OSC controller."""

    def __init__(self, pos=(0.0, 0, 1.0), quat=DOWN):
        self.pos, self.quat, self.gripper = np.array(pos, float), np.array(quat, float), OPEN

    def obs(self):
        q = 0.04 if self.gripper == OPEN else 0.02  # closed around something
        return {"robot0_eef_pos": self.pos.copy(), "robot0_eef_quat": self.quat.copy(),
                "robot0_gripper_qpos": np.array([q, -q])}

    def step(self, action):
        assert np.all(np.abs(action) <= 1 + 1e-9)
        self.pos += 0.4 * 0.05 * np.asarray(action[:3])
        self.gripper = action[6]


def row(pos, gripper, score=0.0):
    return dict(pos=np.array(pos, float), quat=DOWN, gripper=gripper, score=score)


def test_servo_moves_straight_towards_a_far_target():
    a = servo(Arm().obs(), Move(np.array([0.4, 0.2, 1.0]), DOWN, OPEN))
    np.testing.assert_allclose(a, [1, 0.5, 0, 0, 0, 0, OPEN], atol=1e-9)


def test_servo_rotates_about_the_world_axis_by_the_shortest_way():
    half = 0.1 / 2  # target is 0.1 rad about world z from identity
    target = -np.array([0, 0, np.sin(half), np.cos(half)])  # q and -q are the same rotation
    a = servo(Arm(quat=(0, 0, 0, 1)).obs(), Move(np.array([0, 0, 1.0]), target, CLOSE))
    np.testing.assert_allclose(a, [0, 0, 0, 0, 0, 0.2, CLOSE], atol=1e-6)


def descent(closings, n=60):
    """Lowers 1 cm per step from 1.3 m to 1.0 m over steps 0-30, drifting in x."""
    return [row([0.001 * i, 0, 1.0 + 0.01 * max(0, 30 - i)], CLOSE if i in closings else OPEN) for i in range(n)]


def test_re_approach_returns_to_the_last_pose_well_above_the_grasp():
    offset = np.array([0.01, -0.02, 0])
    *_, move = re_approach(descent(range(30, 60)), Arm().obs(), offset, CFG)
    i = 30 - round(CFG.pre_grasp_height / 0.01)
    np.testing.assert_allclose(move.pos, [0.001 * i + 0.01, -0.02, 1.0 + CFG.pre_grasp_height], atol=1e-9)
    assert move.gripper == OPEN


def test_re_approach_opens_and_rises_straight_up_before_moving_sideways():
    arm = Arm(pos=(0.03, 0, 1.0))
    opening, rise, _ = re_approach(descent(range(30, 60)), arm.obs(), np.array([0.02, 0.02, 0]), CFG)
    assert opening.pos is None and opening.gripper == rise.gripper == OPEN
    np.testing.assert_allclose(rise.pos, [0.03, 0, 1.0 + CFG.pre_grasp_height], atol=1e-9)


def test_re_approach_does_not_descend_first_when_already_high():
    moves = re_approach(descent(range(30, 60)), Arm(pos=(0.03, 0, 1.4)).obs(), np.zeros(3), CFG)
    assert [m.pos is None for m in moves] == [True, False]


def test_re_approach_uses_the_latest_grasp_and_ignores_gripper_flicker():
    rows = descent(range(30, 60)) + [row([0.5, 0, 1.0 + 0.01 * max(0, 30 - i)], g) for i, g in
                                     enumerate([OPEN] * 30 + [CLOSE, OPEN, CLOSE, CLOSE])]
    *_, move = re_approach(rows, Arm().obs(), np.zeros(3), CFG)
    np.testing.assert_allclose(move.pos, [0.5, 0, 1.0 + CFG.pre_grasp_height], atol=1e-9)


def test_re_approach_still_clears_the_object_if_the_descent_was_not_recorded():
    rows = [row([0, 0, 1.0], g) for g in (OPEN, CLOSE, CLOSE)]
    *_, move = re_approach(rows, Arm().obs(), np.zeros(3), CFG)
    np.testing.assert_allclose(move.pos, [0, 0, 1.0 + CFG.pre_grasp_height])


def test_re_approach_lifts_when_no_grasp_was_recorded():
    moves = re_approach([row([0, 0, 1.0], OPEN)] * 5, Arm().obs(), np.zeros(3), CFG)
    np.testing.assert_allclose(moves[-1].pos, [0, 0, 1.0 + CFG.retract_height])


def test_release_and_retract_only_acts_when_holding_something():
    arm = Arm()
    assert release_and_retract([row(arm.pos, OPEN)], arm.obs(), np.zeros(3), CFG) == []
    arm.gripper = CLOSE
    opening, lift = release_and_retract([row(arm.pos, CLOSE)], arm.obs(), np.zeros(3), CFG)
    assert opening.gripper == lift.gripper == OPEN
    np.testing.assert_allclose(lift.pos, arm.pos + [0, 0, CFG.retract_height])


class Rollout:
    """Runs a RecoveringPolicy on Arm. The VLA pushes +x and closes at step 15."""

    def __init__(self, alarms, **kw):
        self.vla_steps, self.prompts, self.arm = [], [], Arm()
        self.t = 0
        self.policy = RecoveringPolicy(self.vla, lambda feats, obs, can_alarm: (0.0, alarms(self.t)),
                                       "full task", np.random.default_rng(0), **kw)

    def vla(self, obs, instruction):
        self.vla_steps.append(self.t)
        self.prompts.append(instruction)
        return np.array([0.5, 0, 0, 0, 0, 0, OPEN if self.t < 15 else CLOSE]), np.ones((7, 4), np.float16)

    def run(self, steps):
        self.features = []
        for self.t in range(steps):
            action, features = self.policy(self.arm.obs())
            self.features.append(features)
            self.arm.step(action)
        return self


def test_recovery_replaces_the_policy_and_then_hands_back():
    r = Rollout(lambda t: "grasp_miss" if t == 30 else None).run(100)
    [event] = r.policy.events
    assert (event["mode"], event["primitive"], event["start"]) == ("grasp_miss", "re_approach", 30)
    assert 30 < event["end"] < 80
    assert not set(range(31, event["end"])) & set(r.vla_steps)
    assert set(range(event["end"], 100)) <= set(r.vla_steps)


def test_steps_without_the_policy_have_nan_features_of_the_same_shape():
    r = Rollout(lambda t: "grasp_miss" if t == 30 else None).run(60)
    assert np.isfinite(r.features[30]).all()
    assert np.isnan(r.features[31]).all()
    assert np.stack(r.features).shape == (60, 7, 4)


def test_at_most_two_recoveries_with_a_cooldown_between_them():
    r = Rollout(lambda t: "grasp_miss").run(400)
    assert len(r.policy.events) == CFG.max_recoveries == 2
    first, second = r.policy.events
    assert second["start"] == first["end"] + CFG.cooldown


def test_an_unreachable_target_does_not_block_the_episode():
    r = Rollout(lambda t: "grasp_miss" if t == 30 else None)
    r.arm.step = lambda action: None  # the arm is stuck
    r.run(200)
    assert r.policy.events[0]["end"] <= 30 + CFG.open_steps + 2 * CFG.move_steps


def test_resume_offset_is_lateral_and_one_to_two_centimetres():
    p = Rollout(lambda t: None).policy
    for _ in range(50):
        d = p.sample_offset()
        assert d[2] == 0 and np.all((0.01 <= np.abs(d[:2])) & (np.abs(d[:2]) <= 0.02))


def test_sub_instruction_is_used_for_a_while_then_the_task_prompt_returns():
    r = Rollout(lambda t: "wrong_object" if t == 30 else None,
                sub_instruction=lambda mode, obs: "pick up the tomato sauce").run(300)
    assert r.prompts.count("pick up the tomato sauce") == CFG.prompt_steps
    assert r.prompts[0] == r.prompts[-1] == "full task"


@pytest.mark.parametrize("mode", ["object_drop", "no_progress", None])
def test_rewind_modes_and_undiagnosed_alarms_use_the_plugged_in_rewind(mode):
    calls = []

    def rewind(rows, obs, offset, cfg, mode):
        calls.append(mode)
        return [Move(rows[0]["pos"], rows[0]["quat"], OPEN)]

    r = Rollout(lambda t: (mode or "undiagnosed") if t == 30 else None, rewind=rewind).run(80)
    assert calls == [mode or "undiagnosed"]
    assert r.policy.events[0]["primitive"] == "rewind"


def stall(stall_prompt, **kw):
    """One stall at step 30, rewound to the start."""
    return Rollout(lambda t: "no_progress" if t == 30 else None, cfg=RecoveryConfig(stall_prompt=stall_prompt),
                   rewind=lambda rows, obs, offset, cfg, mode: [Move(rows[0]["pos"], rows[0]["quat"], OPEN)],
                   **{"sub_instruction": lambda mode, obs: "sub goal", **kw}).run(300)


def test_with_stall_prompt_the_policy_resumes_with_the_sub_goal_after_the_rewind():
    r = stall(True)
    [event] = r.policy.events
    assert (event["primitive"], event["prompt"]) == ("rewind", "sub goal")
    used = [t for t, p in zip(r.vla_steps, r.prompts) if p == "sub goal"]
    assert used == list(range(event["end"], event["end"] + CFG.prompt_steps))
    assert r.prompts[-1] == "full task"


def test_without_stall_prompt_or_in_a_generic_baseline_a_stall_only_rewinds():
    for r in (stall(False), stall(True, generic=True)):
        assert set(r.prompts) == {"full task"}
        assert "prompt" not in r.policy.events[0]


def test_every_step_is_logged_with_who_drove_and_which_prompt():
    r = stall(True)
    [event] = r.policy.events
    log = {k: np.array(v) for k, v in r.policy.log.items()}
    assert {len(v) for v in log.values()} == {300}
    assert list(np.flatnonzero(log["recovering"])) == list(range(30, event["end"]))
    assert list(np.flatnonzero(np.isnan(log["score"]))) == list(range(31, event["end"]))
    assert list(np.flatnonzero(log["sub_prompt"])) == [t for t, p in zip(r.vla_steps, r.prompts) if p == "sub goal"]


def test_a_stall_without_a_sub_goal_keeps_the_task_prompt():
    r = stall(True, sub_instruction=lambda mode, obs: None)
    assert set(r.prompts) == {"full task"}
    assert r.policy.events[0]["prompt"] is None


def test_generic_recovery_rewinds_whatever_the_mode():
    r = Rollout(lambda t: "grasp_miss" if t == 30 else None, generic=True,
                rewind=lambda rows, obs, offset, cfg, mode: [Move(None, None, OPEN, 3)]).run(60)
    assert r.policy.events[0]["primitive"] == "rewind"


def test_generic_recovery_does_not_tell_the_rewind_the_mode():
    modes = []

    def rewind(rows, obs, offset, cfg, mode):
        modes.append(mode)
        return [Move(None, None, OPEN, 3)]

    r = Rollout(lambda t: "object_drop" if t == 30 else None, generic=True, rewind=rewind).run(60)
    assert modes == ["undiagnosed"] and r.policy.events[0]["mode"] == "object_drop"


def test_generic_recovery_without_a_rewind_is_refused():
    with pytest.raises(ValueError, match="rewind"):
        Rollout(lambda t: None, generic=True)


def test_the_monitor_is_reset_once_when_each_recovery_ends():
    class Monitor:
        resets = []

        def __call__(self, feats, obs, can_alarm):
            return 0.0, "grasp_miss" if r.t == 30 else None

        def reset(self):
            self.resets.append(r.t)

    r = Rollout(lambda t: None)
    r.policy.monitor = Monitor()
    r.run(100)
    assert Monitor.resets == [r.policy.events[0]["end"]]
