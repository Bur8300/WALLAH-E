"""Failure modes from the true simulator state.

Uses only past steps, so the same rules label logged episodes and drive the
oracle live. They read privileged state: never use them in M1 or M2.

    detector = FailureDetector()
    failure = detector.update(read_facts(env, gripper_command))
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Facts:
    """What the rules need to know about one step."""
    eef: np.ndarray
    closing: bool       # last gripper command
    objects: dict       # movable object -> position
    grasped: frozenset  # movable objects between both finger pads
    placed: dict        # target object -> whether its goal holds
    goals_done: int = 0


@dataclass(frozen=True)
class Failure:
    mode: str
    onset: int  # step where it went wrong
    step: int   # step where the rule could tell
    obj: Optional[str] = None


@dataclass(frozen=True)
class Rules:
    near: float = 0.10         # a closing gripper this close was going for the object
    close_steps: int = 12      # time for the fingers to close
    hold_steps: int = 3        # contact this long is a grasp
    lost_steps: int = 5        # no contact this long is a lost grasp
    away: float = 0.03         # and the object this far from where it sat in the gripper
    lifted: float = 0.02       # higher than this is off its support
    carried: float = 0.06      # higher than this, losing it is a drop and not a slip
    settle_steps: int = 40     # time for a released object to come to rest, up to 36 in real rollouts
    still_steps: int = 60      # well below RecoveryConfig.buffer_steps, so a rewind can leave the spot
    still_eef: float = 0.01
    still_object: float = 0.005


class FailureDetector:
    """Create one per episode, or call reset() after a recovery."""

    def __init__(self, rules=Rules()):
        self.rules, self.t = rules, -1
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.rules.still_steps + 1)
        self.was_open = False   # on the last step
        self.closed_at = None   # an attempt that has not grasped anything yet
        self.aimed_at = None
        self.contact, self.no_contact = {}, 0
        self.held, self.rest_z, self.top_z, self.grip = None, {}, 0.0, None
        self.released = None    # (object, step)

    def update(self, f):
        """Returns a Failure on the step a rule first applies, else None."""
        self.t += 1
        failure = self._holding(f) or self._release(f) or self._attempt(f) or self._still(f)
        self.was_open = not f.closing
        return failure

    def _holding(self, f):
        r = self.rules
        for name, pos in f.objects.items():
            self.contact[name] = self.contact.get(name, 0) + 1 if name in f.grasped else 0
            if name != self.held and not self.contact[name]:
                self.rest_z[name] = pos[2]
        if self.held is None:
            firm = [n for n, steps in self.contact.items() if steps >= r.hold_steps]
            if not firm or not f.closing:
                return None
            self.held, self.no_contact = firm[0], 0
            self.top_z = f.objects[self.held][2]
            self.closed_at = self.released = None
            self.reported = False

        name, z = self.held, f.objects[self.held][2]
        height = self.top_z - self.rest_z.get(name, z)
        if not f.closing:
            self.held = None
            if name in f.placed and height > r.lifted:
                self.released = (name, self.t)
            return None
        if name in f.grasped:
            self.no_contact, self.top_z = 0, max(self.top_z, z)
            self.grip = f.objects[name] - f.eef  # where it sits in the gripper
            if name not in f.placed and not self.reported and z - self.rest_z.get(name, z) > r.lifted:
                self.reported = True
                return Failure("wrong_object", self.t, self.t, name)
            return None
        self.no_contact += 1
        # The pads can lose contact for a while with the object still in the gripper.
        if (self.no_contact < r.lost_steps
                or np.linalg.norm(f.objects[name] - f.eef - self.grip) < r.away):
            return None
        self.held = None
        if name not in f.placed or f.placed[name]:
            return None
        mode = "object_drop" if height > r.carried else "in_grasp_slip"
        return Failure(mode, self.t - self.no_contact + 1, self.t, name)

    def _release(self, f):
        if self.released is None or self.t - self.released[1] < self.rules.settle_steps:
            return None
        (name, step), self.released = self.released, None
        return None if f.placed[name] else Failure("wrong_placement", step, self.t, name)

    def _attempt(self, f):
        if f.closing and self.was_open:
            open_targets = {n: np.linalg.norm(f.objects[n] - f.eef) for n, ok in f.placed.items() if not ok}
            self.aimed_at = min(open_targets, key=open_targets.get, default=None)
            near = self.aimed_at is not None and open_targets[self.aimed_at] < self.rules.near
            self.closed_at = self.t if near else None
        if not f.closing:
            self.closed_at = None
        if self.closed_at is None or self.t - self.closed_at < self.rules.close_steps:
            return None
        step, self.closed_at = self.closed_at, None
        return None if self.contact.get(self.aimed_at) else Failure("grasp_miss", step, self.t, self.aimed_at)

    def _still(self, f):
        r = self.rules
        self.history.append(f)
        if len(self.history) <= r.still_steps:
            return None

        def spread(points):
            return np.ptp(np.stack(points), axis=0).max()

        if (len({h.goals_done for h in self.history}) > 1
                or spread([h.eef for h in self.history]) > r.still_eef
                or any(spread([h.objects[n] for h in self.history]) > r.still_object for n in f.objects)):
            return None
        self.history.clear()
        return Failure("no_progress", self.t - r.still_steps, self.t)


def goals_done(env):
    """Whether each of the task's goals holds now, in the BDDL file's order."""
    return [bool(env.env._eval_predicate(g)) for g in env.env.parsed_problem["goal_state"]]


def read_facts(env, gripper_command):
    """Facts from a LIBERO environment, for the state it is in now."""
    e = env.env
    goals, done = e.parsed_problem["goal_state"], goals_done(env)
    placed = {}
    for goal, ok in zip(goals, done):
        if goal[1] in e.objects_dict:
            placed[goal[1]] = placed.get(goal[1], True) and ok
    gripper = e.robots[0].gripper
    return Facts(
        eef=np.array(e.sim.data.site_xpos[e.robots[0].eef_site_id]),
        closing=bool(gripper_command > 0),
        objects={n: np.array(e.sim.data.body_xpos[e.obj_body_id[n]]) for n in e.objects_dict},
        grasped=frozenset(n for n, o in e.objects_dict.items() if e._check_grasp(gripper, o)),
        placed=placed, goals_done=sum(done))
