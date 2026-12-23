import numpy as np

from diagnosis.labeler import Facts, FailureDetector, Rules

R = Rules()


def play(steps, detector=None):
    """steps: (count, closing, held object or None, height, extra) tuples."""
    d, found, t = detector or FailureDetector(), [], 0
    for count, closing, held, height, extra in steps:
        for _ in range(count):
            t += 1
            eef = np.array([0.02 * np.sin(t), 0, height])  # keeps moving
            objects = {"soup": np.zeros(3), "milk": np.array([0.5, 0, 0])}
            if extra.get("far"):
                eef = eef + [0.3, 0.3, 0]
            if extra.get("obj"):
                objects[extra["obj"]] = np.array([0.0, 0, height])
            if extra.get("still"):
                eef = np.array([0.3, 0.3, 0.3])
            f = d.update(Facts(eef, closing, objects, frozenset([held] if held else []),
                               {"soup": extra.get("placed", False)}))
            if f:
                found.append(f)
    return found


def carry(obj="soup", top=0.2):
    """Approach, grasp and lift."""
    return [(10, False, None, 0.0, {}), (6, True, obj, 0.0, {})] + [
        (1, True, obj, h, {"obj": obj}) for h in np.linspace(0, top, 20)]


def modes(found):
    return [f.mode for f in found]


def test_a_clean_pick_and_place_is_not_a_failure():
    assert play(carry() + [(40, False, None, 0.0, {"obj": "soup", "placed": True, "far": True})]) == []


def test_closing_on_nothing_near_the_target_is_a_grasp_miss_from_the_closing_step():
    [f] = play([(10, False, None, 0.0, {}), (30, True, None, 0.0, {})])
    assert (f.mode, f.onset, f.step, f.obj) == ("grasp_miss", 10, 10 + R.close_steps, "soup")


def test_closing_far_from_any_target_is_not_a_grasp_attempt():
    # e.g. a closed gripper used to push a drawer or turn a knob
    assert play([(10, False, None, 0.0, {"far": True}), (30, True, None, 0.0, {"far": True})]) == []


def test_a_quick_reopen_is_not_yet_a_miss():
    assert play([(10, False, None, 0.0, {}), (5, True, None, 0.0, {}), (30, False, None, 0.0, {})]) == []


def test_losing_the_object_low_is_a_slip_and_high_is_a_drop():
    lost = [(20, True, None, 0.0, {"far": True})]
    assert modes(play(carry(top=0.04) + lost)) == ["in_grasp_slip"]
    assert modes(play(carry(top=0.2) + lost)) == ["object_drop"]


def test_contact_flicker_is_not_a_lost_grasp():
    flicker = [(R.lost_steps - 1, True, None, 0.2, {"obj": "soup"}), (5, True, "soup", 0.2, {"obj": "soup"})]
    assert play(carry() + flicker * 3) == []


def test_releasing_outside_the_goal_is_a_wrong_placement_from_the_release():
    [f] = play(carry() + [(R.settle_steps + 5, False, None, 0.0, {"obj": "soup", "far": True})])
    assert (f.mode, f.onset, f.step) == ("wrong_placement", 36, 36 + R.settle_steps)


def test_an_object_that_reaches_the_goal_late_is_not_misplaced():
    falling = [(36, False, None, 0.0, {"obj": "soup", "far": True})]
    landed = [(20, False, None, 0.0, {"obj": "soup", "placed": True, "far": True})]
    assert play(carry() + falling + landed) == []


def test_lifting_a_non_target_is_a_wrong_object_reported_once():
    [f] = play(carry("milk") + [(20, True, "milk", 0.2, {"obj": "milk"})])
    assert (f.mode, f.obj) == ("wrong_object", "milk")


def test_standing_still_is_no_progress():
    [f] = play([(R.still_steps + 5, False, None, 0.0, {"still": True})])
    assert (f.mode, f.onset, f.step) == ("no_progress", 0, R.still_steps)


def test_reset_forgets_an_attempt_but_keeps_counting_steps():
    d = FailureDetector()
    play([(10, False, None, 0.0, {}), (5, True, None, 0.0, {})], d)
    d.reset()
    assert play([(20, True, None, 0.0, {})], d) == []
    assert d.t == 34


def test_numpy_gripper_flags_work_like_python_ones():
    # Logged actions are numpy arrays, so comparisons on them give numpy bools.
    no, yes = np.bool_(False), np.bool_(True)
    assert modes(play([(10, no, None, 0.0, {}), (30, yes, None, 0.0, {})])) == ["grasp_miss"]


def test_a_contact_gap_is_not_a_drop_while_the_object_follows_the_gripper():
    d, found = FailureDetector(), []
    for t in range(80):
        z = 0.01 * max(0, min(t, 60) - 10)
        held = 5 <= t and not 30 <= t < 45  # 15 steps without contact on both pads, still rising
        f = d.update(Facts(np.array([0.0, 0, z]), t >= 3, {"soup": np.array([0.0, 0, z])},
                           frozenset(["soup"] if held else []), {"soup": False}))
        found += [f] if f else []
    assert found == []


def test_a_drop_is_dated_from_the_last_contact_even_if_the_object_falls_later():
    d, found = FailureDetector(), []
    for t in range(60):
        z = 0.01 * max(0, t - 10)
        soup = z if t < 40 else 0.0
        f = d.update(Facts(np.array([0.0, 0, z]), t >= 3, {"soup": np.array([0.0, 0, soup])},
                           frozenset(["soup"] if 5 <= t < 30 else []), {"soup": False}))
        found += [f] if f else []
    assert [(f.mode, f.onset, f.step) for f in found] == [("object_drop", 30, 40)]
