"""Sub-instructions for wrong_object and wrong_placement.

M2 only picks which sub-goal is unfinished; the prompt itself is fixed text.
"""
from string import ascii_uppercase

from diagnosis.client import CAMERAS, ask, make_grid


def _basket(*items):
    return [(f"the {x} is in the basket", f"pick up the {x} and put it in the basket") for x in items]


# Instruction -> [(finished state, sub-instruction), ...], checked against LIBERO's BDDL goals.
# Empty: keep the task prompt.
SUB_GOALS = {
    "put both the alphabet soup and the tomato sauce in the basket": _basket("alphabet soup", "tomato sauce"),
    "put both the cream cheese box and the butter in the basket": _basket("cream cheese box", "butter"),
    "turn on the stove and put the moka pot on it": [
        ("the stove is turned on", "turn on the stove"),
        ("the moka pot is on the stove", "put the moka pot on the stove")],
    "put the black bowl in the bottom drawer of the cabinet and close it": [
        ("the black bowl is in the bottom drawer", "put the black bowl in the bottom drawer of the cabinet"),
        ("the bottom drawer is closed", "close the bottom drawer of the cabinet")],
    "put the white mug on the left plate and put the yellow and white mug on the right plate": [
        ("the white mug is on the left plate", "put the white mug on the left plate"),
        ("the yellow and white mug is on the right plate", "put the yellow and white mug on the right plate")],
    "pick up the book and place it in the back compartment of the caddy": [],  # only one sub-goal
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": [
        ("the white mug is on the plate", "put the white mug on the plate"),
        ("the chocolate pudding is to the right of the plate", "put the chocolate pudding to the right of the plate")],
    "put both the alphabet soup and the cream cheese box in the basket": _basket("alphabet soup", "cream cheese box"),
    "put both moka pots on the stove": [],  # both sub-goals would give the same prompt
    "put the yellow and white mug in the microwave and close it": [
        ("the yellow and white mug is in the microwave", "put the yellow and white mug in the microwave"),
        ("the microwave door is closed", "close the microwave")],
}

# The sub-goals (instruction, index) whose prompt OpenVLA followed in the prompt test: reached
# within 150 steps in at least 5 of 10 episodes. For all others the task prompt stays.
FOLLOWED = {
    ("put both the cream cheese box and the butter in the basket", 0),
    ("turn on the stove and put the moka pot on it", 0),
    ("put the white mug on the left plate and put the yellow and white mug on the right plate", 0),
    ("put the white mug on the plate and put the chocolate pudding to the right of the plate", 0),
}


def sub_prompt(instruction, index):
    """The prompt for one sub-goal, or None to keep the task prompt."""
    return SUB_GOALS[instruction][index][1] if (instruction, index) in FOLLOWED else None


def make_sub_instruction(instruction):
    goals = SUB_GOALS[instruction]  # an unknown task is an error, not a silent None
    letters = list(ascii_uppercase[:len(goals)])

    def sub_instruction(mode, obs):
        if not goals:
            return None
        states = "\n".join(f"{x}: {state}" for x, (state, _) in zip(letters, goals))
        prompt = (f'A robot arm is doing this task: "{instruction}".\n'
                  "Top: workspace camera. Bottom: camera on the robot's wrist.\n"
                  f"The task is finished when all of these are true:\n{states}\n"
                  "Which one is not true yet? An object still held by the gripper is not in place. "
                  "If several are not true yet, choose the first of them.\n"
                  "Answer with the letter only.")
        # Only the images: obs also holds true object positions, which we must not use.
        r = ask(make_grid([{k: obs[k] for k in CAMERAS}]), prompt, letters,
                kind="sub_goal", instruction=instruction, mode=mode)
        return sub_prompt(instruction, letters.index(r["choice"])) if r["choice"] else None
    return sub_instruction
