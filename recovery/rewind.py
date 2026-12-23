"""Rewinding: drive the arm back along the poses it came from.

Both versions only go to a pose at least MIN_DISTANCE away. Most failures are
stalls, and going back a set number of steps from a stall ends where it began.
"""
import numpy as np

from recovery.controller import OPEN, Move

MIN_DISTANCE = 0.05    # metres between the arm now and the pose to return to
SAFE_STEPS = 5         # this many low scores in a row make a step safe
FIXED_STEPS = 30       # how far rewind_fixed goes back
STILL_WINDOW = 5       # the arm stood still at a step if over this many steps
STILL_DISTANCE = 0.005  # it moved less than this
WAYPOINT_GAP = 5       # rows between waypoints
WAYPOINT_STEPS = 10    # give up on a waypoint after this many steps


def make_rewind(tau_low):
    """Rewind to the last step that M1 scored as safe."""
    def rewind(rows, obs, offset, cfg, mode):
        target = last_safe(rows, obs, tau_low)
        return _go_back(rows, 0 if target is None else target, offset, cfg, mode)
    return rewind


def rewind_fixed(rows, obs, offset, cfg, mode):
    """Rewind FIXED_STEPS steps, not counting those where the arm stood still."""
    return _go_back(rows, _steps_back(rows, _far(rows, obs), FIXED_STEPS), offset, cfg, mode)


def _far(rows, obs):
    here = obs["robot0_eef_pos"]
    return [np.linalg.norm(r["pos"] - here) >= MIN_DISTANCE for r in rows]


def last_safe(rows, obs, tau_low):
    """Index of the latest far row that ends a run of safe scores, None without one."""
    far, safe = _far(rows, obs), [r["score"] < tau_low for r in rows]
    for i in range(len(rows) - 1, SAFE_STEPS - 2, -1):
        if far[i] and all(safe[i - SAFE_STEPS + 1:i + 1]):
            return i
    return None


def _steps_back(rows, far, steps):
    """Index of the latest far row with at least `steps` moving steps after it, else the oldest."""
    moved = 0
    for i in range(len(rows) - 1, -1, -1):
        if moved >= steps and far[i]:
            return i
        # Over a window, because a stalled arm still jitters from step to step.
        before = rows[max(0, i - STILL_WINDOW)]
        moved += np.linalg.norm(rows[i]["pos"] - before["pos"]) >= STILL_DISTANCE
    return 0


def _go_back(rows, target, offset, cfg, mode):
    grip = [r["gripper"] for r in rows[target:]]
    grasped = any(a < 0 < b for a, b in zip(grip, grip[1:]))
    release = mode == "object_drop" or grasped
    gripper = OPEN if release else grip[-1]
    moves = [Move(None, None, OPEN, cfg.open_steps)] if release else []
    # The offset only at the end: on the way back, the recorded path is the one known to be free.
    for i in range(len(rows) - 1 - WAYPOINT_GAP, target, -WAYPOINT_GAP):
        moves.append(Move(rows[i]["pos"], rows[i]["quat"], gripper, WAYPOINT_STEPS))
    end = rows[target]
    return moves + [Move(end["pos"] + offset, end["quat"], gripper, WAYPOINT_STEPS)]
