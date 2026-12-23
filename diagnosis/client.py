"""M2 as seen from the rollout workers. Runs in the OpenVLA venv: stdlib and numpy only."""
import base64
import json
import os
import time
import urllib.request

import numpy as np

URL = "http://127.0.0.1:8765"  # override with the M2_URL environment variable
TIMEOUT_S = 120  # up to 4 workers queue for one server
FRAME_GAP = 10  # steps between frames, as in recovery.cascade.Cascade
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")

NO_FAILURE = "none"  # not "no_failure", which would start with the same token as no_progress
MODES = {
    "grasp_miss": "the gripper closed near the target object but did not get hold of it",
    "in_grasp_slip": "the object slipped out of the gripper while it was being lifted",
    "object_drop": "the object fell while it was being carried",
    "no_progress": "the arm and the objects have barely moved for a while",
    "wrong_object": "the gripper grasped an object that the task does not ask for",
    "wrong_placement": "the object was released outside the place where the task wants it",
}


def make_grid(frames):
    """Workspace on top, wrist below, time from left to right. LIBERO's images are upside down."""
    return np.concatenate([np.concatenate([f[cam][::-1, ::-1] for f in frames], axis=1) for cam in CAMERAS])


def ask(image, prompt, choices, **info):
    """Raises if the server is unreachable, too slow or failing."""
    body = json.dumps(dict(image=base64.b64encode(image.tobytes()).decode(), shape=image.shape,
                           prompt=prompt, choices=choices, sent=time.time(),
                           info={"pid": os.getpid(), **info})).encode()
    request = urllib.request.Request(os.environ.get("M2_URL", URL), body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        return json.load(response)


def diagnosis_prompt(n_frames, instruction):
    # Never ask a yes/no question: "No" is also how no_progress starts, so it would
    # count as a failure in the probability.
    ages = [FRAME_GAP * i for i in reversed(range(n_frames))]
    columns = ", ".join("now" if a == 0 else f"{a} steps ago" for a in ages)
    modes = "\n".join(f"{name}: {text}" for name, text in MODES.items())
    return (f'A robot arm is doing this task: "{instruction}".\n'
            "The image is a grid. Top row: workspace camera. Bottom row: camera on the robot's wrist. "
            f"Columns from left to right: {columns} (20 steps are one second).\n"
            "Which label best describes what is happening now?\n"
            f"{NO_FAILURE}: the robot is working on the task normally\n{modes}\n"
            "Answer with the label only.")


def query(frames, instruction):
    """Everything M2 says: mode (None if no failure or unreadable), p_failure, raw, choice, ms."""
    return query_grid(make_grid(frames), len(frames), instruction)


def query_grid(grid, n_frames, instruction):
    """query for frames that are already one image."""
    r = ask(grid, diagnosis_prompt(n_frames, instruction), [NO_FAILURE, *MODES],
            kind="diagnose", instruction=instruction, n_frames=n_frames)
    return {**r, "mode": r["choice"] if r["choice"] in MODES else None, "p_failure": r["p_not_first"]}


def diagnose(frames, instruction):
    """Returns None, or one of: grasp_miss, in_grasp_slip, object_drop,
    no_progress, wrong_object, wrong_placement."""
    return query(frames, instruction)["mode"]
