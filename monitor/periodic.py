"""The blind baseline: alarms on a schedule, whatever the robot is doing."""


class Periodic:
    """Create one per episode. Counts policy steps, so not those spent recovering.

    It has no real score, so use it with rewind_fixed: to make_rewind every step would look safe.
    """

    def __init__(self, every):
        self.every, self.steps = every, 0

    def __call__(self, features, obs, can_alarm=True):
        """Returns (score, failure mode or None)."""
        self.steps += 1
        return 0.0, "undiagnosed" if can_alarm and self.steps % self.every == 0 else None
