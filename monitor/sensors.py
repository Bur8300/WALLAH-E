"""Failure detection and diagnosis from the robot's own sensors: arm position, finger width, gripper command.

No object positions and no VLM, so it could run on a real robot. It tells the two most
common failures apart: no_progress (the arm stopped) and grasp_miss (closed on nothing).
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

SAFE, FAILING = 0.0, 1.0
TAU_LOW = 0.5  # for a rewind that looks for steps scored as safe


@dataclass(frozen=True)
class SensorRules:
    still_steps: int = 60       # the arm stopped if over this many steps
    still_distance: float = 0.01  # it stayed within this, in metres
    close_steps: int = 20       # time for the fingers to close
    empty_width: float = 0.002  # closer together than this, they hold nothing. Real grasps can be 4 mm
    grace: int = 60             # steps from a missed grasp to the alarm, as the policy often tries again


class Sensors:
    """Monitor for RecoveringPolicy. Create one per episode.

    gripper() -> last gripper command. rows: the controller's pose buffer.
    score, tau_high: optionally M1, whose alarms without a sensor failure are "undiagnosed".
    """

    def __init__(self, gripper, rows, rules=SensorRules(), score=None, tau_high=None):
        self.gripper, self.rows, self.rules = gripper, rows, rules
        self.score, self.tau_high = score, tau_high
        self._forget()

    def _forget(self):
        self.poses = deque(maxlen=self.rules.still_steps + 1)
        self.t, self.closed_at, self.missed_at = -1, None, None

    def reset(self):
        self._forget()
        getattr(self.score, "reset", lambda: None)()

    def _failure(self, obs):
        """Returns (mode, steps since it began), or (None, 0)."""
        r = self.rules
        self.t += 1
        self.poses.append(np.array(obs["robot0_eef_pos"]))
        if self.gripper() < 0:
            self.closed_at = None
        elif self.closed_at is None:
            self.closed_at = self.t
        if self.closed_at is not None and self.t - self.closed_at == r.close_steps:
            if abs(np.subtract(*obs["robot0_gripper_qpos"])) >= r.empty_width:
                self.missed_at = None  # it holds something now
            elif self.missed_at is None:
                self.missed_at = self.closed_at
        if self.missed_at is not None and self.t - self.missed_at >= r.grace:
            return "grasp_miss", self.t - self.missed_at
        if len(self.poses) > r.still_steps and np.ptp(np.stack(self.poses), axis=0).max() <= r.still_distance:
            return "no_progress", r.still_steps
        return None, 0

    def __call__(self, features, obs, can_alarm=True):
        """Returns (score, failure mode or None)."""
        mode, since = self._failure(obs)
        score = self.score(features) if self.score else FAILING if mode else SAFE
        if not can_alarm:
            return score, None
        if mode:
            # Only now is it known when things went wrong. This step's row is not in yet.
            for row in list(self.rows)[-since:]:
                row["score"] = FAILING
            return score, mode
        return score, "undiagnosed" if self.score and score > self.tau_high else None
