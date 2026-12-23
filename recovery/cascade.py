"""M1 -> M2 routing: a cheap score every step, the VLM only when it matters."""
from collections import deque

UNDIAGNOSED = "undiagnosed"


class Cascade:
    """score(features) -> float is M1. diagnose(frames, instruction) -> mode or None is M2.

    frames: recent {agentview_image, robot0_eye_in_hand_image} dicts, oldest
    first, as LIBERO returns them (upside down).
    """

    CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")

    def __init__(self, score, diagnose, instruction, tau_low, tau_high,
                 query_gap=10, n_frames=4, frame_gap=10):
        self.score, self.diagnose, self.instruction = score, diagnose, instruction
        self.tau_low, self.tau_high = tau_low, tau_high
        self.query_gap, self.frame_gap = query_gap, frame_gap
        self.frames = deque(maxlen=(n_frames - 1) * frame_gap + 1)
        self.since_query = query_gap
        self.vlm_calls = 0

    def reset(self):
        """Forget the past, after a recovery has moved the arm away from it."""
        getattr(self.score, "reset", lambda: None)()
        self.frames.clear()
        self.since_query = self.query_gap

    def __call__(self, features, obs, can_alarm=True):
        """Returns (score, failure mode or None)."""
        self.frames.append({k: obs[k] for k in self.CAMERAS})
        self.since_query += 1
        s = self.score(features)
        certain = s > self.tau_high
        if not can_alarm or s < self.tau_low or (not certain and self.since_query < self.query_gap):
            return s, None
        self.since_query = 0
        self.vlm_calls += 1
        mode = self.diagnose(list(self.frames)[::-1][::self.frame_gap][::-1], self.instruction)
        return s, mode or (UNDIAGNOSED if certain else None)
