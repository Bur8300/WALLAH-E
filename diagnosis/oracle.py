"""Monitor that knows the true failure and its mode, in place of M1 and M2."""
from diagnosis.labeler import FailureDetector
from diagnosis.reprompt import SUB_GOALS, sub_prompt

SAFE, FAILING = 0.0, 1.0
TAU_LOW = 0.5  # for a rewind that looks for steps scored as safe


class Oracle:
    """facts() -> Facts for the current state. rows: the controller's pose buffer.

    Alarms `grace` steps after the failure began, because the policy often fixes
    its own mistake, such as by grasping again. A stall takes as long to detect.
    """

    def __init__(self, facts, rows, grace=60):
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
        since = self.detector.t - self.failure.onset
        if not can_alarm or since < self.grace:
            return FAILING, None
        # Only now is it known when things went wrong. This step's row is not in yet.
        for row in list(self.rows)[-since:] if since else []:
            row["score"] = FAILING
        return FAILING, self.failure.mode

    def _fixed(self, f):
        # By what the detector holds: single steps with or without contact mean little.
        mode, obj = self.failure.mode, self.failure.obj
        if mode == "no_progress":
            return False
        if mode == "wrong_object":
            return self.detector.held != obj
        return self.detector.held == obj or f.placed[obj]


# Where SUB_GOALS lists the goals in another order than LIBERO's BDDL file.
BDDL_INDEX = {"put the black bowl in the bottom drawer of the cabinet and close it": (1, 0)}


def true_sub_instruction(instruction, goals_done):
    """Like reprompt.make_sub_instruction, but the simulator says what is unfinished, not M2.

    goals_done() -> one bool per goal, in the BDDL file's order.
    """
    goals = SUB_GOALS[instruction]
    index = BDDL_INDEX.get(instruction, range(len(goals)))

    def sub_instruction(mode, obs):
        done = goals_done()
        unfinished = next((g for g, i in zip(range(len(goals)), index) if not done[i]), None)
        return None if unfinished is None else sub_prompt(instruction, unfinished)
    return sub_instruction
