"""Closed-loop recovery around a frozen policy.

RecoveringPolicy stands in for the policy inside rollouts.episode.run_episode.
Recovery actions go through the same env.step as the policy's, so they count
toward the episode's step limit, and nothing is reset or teleported.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

OPEN, CLOSE = -1.0, 1.0  # as sent to LIBERO
POS_SCALE, ROT_SCALE = 0.05, 0.5  # metres / radians per unit of OSC_POSE action

PRIMITIVE = {
    "grasp_miss": "re_approach", "in_grasp_slip": "re_approach",
    "object_drop": "rewind", "no_progress": "rewind", "undiagnosed": "rewind",
    "wrong_object": "re_prompt", "wrong_placement": "re_prompt",
}


@dataclass(frozen=True)
class RecoveryConfig:
    max_recoveries: int = 2
    cooldown: int = 12          # policy steps before the next alarm is allowed
    buffer_steps: int = 150     # reaches back past a stall, which takes 60 steps to detect
    pre_grasp_height: float = 0.08  # above the grasp, so the fingers clear the object
    open_steps: int = 8
    move_steps: int = 40        # give up on a target after this many steps
    retract_height: float = 0.09
    min_grip_width: float = 0.005  # fingers closed further than this hold nothing
    prompt_steps: int = 150     # policy steps with the sub-instruction
    stall_prompt: bool = False  # after rewinding from no_progress, also use the sub-instruction


@dataclass(frozen=True)
class Move:
    """Drive to a pose, or hold still for max_steps if pos is None."""
    pos: Optional[np.ndarray]
    quat: Optional[np.ndarray]  # xyzw
    gripper: float
    max_steps: int = 40
    pos_tol: float = 0.01
    rot_tol: float = 0.1

    def reached(self, obs):
        if self.pos is None:
            return False
        return (np.linalg.norm(self.pos - obs["robot0_eef_pos"]) < self.pos_tol
                and np.linalg.norm(rotation_to(self.quat, obs["robot0_eef_quat"])) < self.rot_tol)


def rotation_to(target, current):
    """World-frame axis-angle rotation taking current to target (xyzw)."""
    v, w, cv, cw = target[:3], target[3], -current[:3], current[3]
    rv, rw = w * cv + cw * v + np.cross(v, cv), w * cw - v @ cv
    if rw < 0:
        rv, rw = -rv, -rw
    n = np.linalg.norm(rv)
    return np.zeros(3) if n < 1e-9 else 2 * np.arctan2(n, rw) * rv / n


def servo(obs, move):
    """One OSC_POSE action towards a move's target, in a straight line."""
    if move.pos is None:
        return np.array([0, 0, 0, 0, 0, 0, move.gripper], float)
    dp = (move.pos - obs["robot0_eef_pos"]) / POS_SCALE
    dr = rotation_to(move.quat, obs["robot0_eef_quat"]) / ROT_SCALE
    return np.concatenate((dp / max(1, np.abs(dp).max()), dr / max(1, np.abs(dr).max()), [move.gripper]))


def _open_and_lift(obs, offset, cfg):
    target = obs["robot0_eef_pos"] + offset + [0, 0, cfg.retract_height]
    return [Move(None, None, OPEN, cfg.open_steps),
            Move(target, obs["robot0_eef_quat"].copy(), OPEN, cfg.move_steps)]


def re_approach(rows, obs, offset, cfg):
    """Open, then go back above the object to where the last grasp began."""
    grip = [r["gripper"] for r in rows]
    closings = [i for i in range(1, len(grip)) if grip[i - 1] < 0 < grip[i]]
    if not closings:
        return _open_and_lift(obs, offset, cfg)
    before = rows[:closings[-1] + 1]
    height = before[-1]["pos"][2] + cfg.pre_grasp_height
    # In logged rollouts the arm is only 2-6 cm up 10 steps before closing, with
    # the fingers still around the object, so search by height and not by steps.
    pre = next((r for r in reversed(before) if r["pos"][2] >= height - 1e-6), before[-1])
    target = np.array([*pre["pos"][:2], max(pre["pos"][2], height)]) + offset
    moves = [Move(None, None, OPEN, cfg.open_steps)]
    here = obs["robot0_eef_pos"]
    if here[2] < height:
        moves.append(Move(np.array([*here[:2], height]), obs["robot0_eef_quat"].copy(), OPEN, cfg.move_steps))
    return moves + [Move(target, pre["quat"], OPEN, cfg.move_steps)]


def release_and_retract(rows, obs, offset, cfg):
    """Let go of a held object and lift clear. No motion if nothing is held."""
    width = abs(np.subtract(*obs["robot0_gripper_qpos"]))
    if rows[-1]["gripper"] < 0 or width < cfg.min_grip_width:
        return []
    return _open_and_lift(obs, np.zeros(3), cfg)


class RecoveringPolicy:
    """Create one per episode.

    policy(obs, instruction) -> (action, features)
    monitor(features, obs, can_alarm) -> (score, failure mode or None);
        monitor.reset(), if it has one, is called when a recovery ends
    rewind(rows, obs, offset, cfg, mode) -> [Move, ...]; rows are the buffered
        {pos, quat, gripper, score} dicts, oldest first
    sub_instruction(mode, obs) -> prompt, or None to keep the task prompt
    generic: rewind on every alarm, whatever the mode (the baseline)
    """

    def __init__(self, policy, monitor, instruction, rng, rewind=None,
                 sub_instruction=lambda mode, obs: None, generic=False, cfg=RecoveryConfig()):
        if generic and rewind is None:
            raise ValueError("generic recovery needs a rewind")
        self.policy, self.monitor, self.instruction, self.rng = policy, monitor, instruction, rng
        self.rewind, self.sub_instruction, self.generic, self.cfg = rewind, sub_instruction, generic, cfg
        self.rows = deque(maxlen=cfg.buffer_steps)
        self.events = []
        self.moves, self.move_step = deque(), 0
        self.t, self.alarm_from = 0, 0
        self.last_gripper = OPEN
        self.prompt, self.prompt_left = None, 0
        # One entry per step. The score is NaN where the monitor was not asked.
        self.log = {"score": [], "recovering": [], "sub_prompt": []}

    def sample_offset(self):
        """Without this, a greedy policy resumes into the same mistake."""
        xy = self.rng.uniform(0.01, 0.02, 2) * self.rng.choice([-1, 1], 2)
        return np.array([*xy, 0.0])

    def __call__(self, obs):
        self.score, prompted = np.nan, self.prompt_left > 0
        action, features = self._act(obs)
        recovering = bool(self.moves)
        self.log["score"].append(float(self.score))
        self.log["recovering"].append(recovering)
        self.log["sub_prompt"].append(prompted and not recovering)
        self.last_gripper = float(action[6])
        self.t += 1
        return action, features

    def _act(self, obs):
        if self.moves:
            action = self._recovery_action(obs)
            if action is not None:
                return action, np.full_like(self.features, np.nan)
            self._finish()

        prompt = self.instruction
        if self.prompt_left > 0:
            prompt, self.prompt_left = self.prompt, self.prompt_left - 1
        action, self.features = self.policy(obs, prompt)
        can_alarm = len(self.events) < self.cfg.max_recoveries and self.t >= self.alarm_from
        score, mode = self.monitor(self.features, obs, can_alarm)
        self.score = score
        alarm = can_alarm and mode is not None
        # On an alarm the policy's action is dropped, so its gripper command is too.
        self.rows.append(dict(pos=obs["robot0_eef_pos"].copy(), quat=obs["robot0_eef_quat"].copy(),
                              gripper=self.last_gripper if alarm else float(action[6]), score=score))
        if not alarm:
            return action, self.features
        self._start(mode, score, obs)
        if not self.moves:
            self._finish()
            return action, self.features
        recovery = self._recovery_action(obs)
        if recovery is None:  # already at the target
            self._finish()
            return action, self.features
        return recovery, self.features

    def _start(self, mode, score, obs):
        primitive = "rewind" if self.generic else PRIMITIVE[mode]
        rows, offset = list(self.rows), self.sample_offset()
        if primitive == "re_approach":
            moves = re_approach(rows, obs, offset, self.cfg)
        elif primitive == "re_prompt":
            moves = release_and_retract(rows, obs, offset, self.cfg)
        elif self.rewind is None:
            raise NotImplementedError(f"{mode} needs a rewind, and none was given")
        else:
            # The generic baseline must not profit from knowing the mode, e.g. that an object was dropped.
            moves = self.rewind(rows, obs, offset, self.cfg, "undiagnosed" if self.generic else mode)
        self.moves, self.move_step = deque(moves), 0
        event = dict(mode=mode, primitive=primitive, score=float(score), start=self.t, end=None)
        if primitive == "re_prompt" or (self.cfg.stall_prompt and mode == "no_progress" and not self.generic):
            self.prompt = event["prompt"] = self.sub_instruction(mode, obs)
            self.prompt_left = self.cfg.prompt_steps if self.prompt else 0
        self.events.append(event)

    def _recovery_action(self, obs):
        while self.moves:
            move = self.moves[0]
            if self.move_step < move.max_steps and not move.reached(obs):
                self.move_step += 1
                return servo(obs, move)
            self.moves.popleft()
            self.move_step = 0
        return None

    def _finish(self):
        self.events[-1]["end"] = self.t  # first step back under the policy
        self.alarm_from = self.t + self.cfg.cooldown
        self.rows.clear()  # so a later rewind cannot return into this failure
        getattr(self.monitor, "reset", lambda: None)()  # or old evidence would alarm again
