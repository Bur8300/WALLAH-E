"""Monitor that knows the true failure and its mode, in place of M1 and M2."""
from diagnosis.labeler import FailureDetector

SAFE, FAILING = 0.0, 1.0
TAU_LOW = 0.5  # for a rewind that looks for steps scored as safe


class Oracle:
    """facts() -> Facts for the current state. rows: the controller's pose buffer.

    Waits `grace` steps before alarming, because the policy sometimes fixes its
    own mistake, such as by grasping again.
    """

    def __init__(self, facts, rows, grace=10):
        self.facts, self.rows, self.grace = facts, rows, grace
        self.detector, self.failure = FailureDetector(), None

    def reset(self):
        self.detector.reset()
        self.failure = None

    def __call__(self, features, obs, can_alarm=True):
        """Returns (score, failure mode or None)."""
        f = self.facts()
        self.failure = self.detector.update(f) or self.failure
        if self.failure and self._fixed(f):
            self.failure = None
        if self.failure is None:
            return SAFE, None
        waited = self.detector.t - self.failure.step
        if not can_alarm or (waited < self.grace and self.failure.mode != "no_progress"):
            return FAILING, None
        # Only now is it known when things went wrong. This step's row is not in yet.
        since = self.detector.t - self.failure.onset
        for row in list(self.rows)[-since:] if since else []:
            row["score"] = FAILING
        return FAILING, self.failure.mode

    def _fixed(self, f):
        mode, obj = self.failure.mode, self.failure.obj
        if mode == "no_progress":
            return False
        if mode == "wrong_object":
            return obj not in f.grasped
        return obj in f.grasped or f.placed[obj]
