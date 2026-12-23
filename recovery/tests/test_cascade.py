import numpy as np

from recovery.cascade import Cascade

OBS = {"agentview_image": np.zeros((2, 2, 3)), "robot0_eye_in_hand_image": np.zeros((2, 2, 3))}


def run(scores, answer, gap=10):
    calls = []

    def diagnose(frames, instruction):
        calls.append(len(frames))
        return answer

    c = Cascade(lambda f: f, diagnose, "task", tau_low=0.3, tau_high=0.7, query_gap=gap)
    return [c(s, OBS)[1] for s in scores], calls


def test_low_scores_never_call_the_vlm():
    assert run([0.1, 0.29], "grasp_miss") == ([None, None], [])


def test_uncertain_scores_alarm_only_if_the_vlm_confirms():
    assert run([0.5], "grasp_miss")[0] == ["grasp_miss"]
    assert run([0.5], None)[0] == [None]


def test_high_scores_alarm_even_if_the_vlm_sees_no_failure():
    assert run([0.9], None)[0] == ["undiagnosed"]


def test_uncertain_scores_do_not_query_the_vlm_every_step():
    assert len(run([0.5] * 21, None, gap=10)[1]) == 3


def test_a_high_score_is_diagnosed_even_right_after_an_uncertain_query():
    alarms, calls = run([0.5, 0.9], None)
    assert alarms == [None, "undiagnosed"] and len(calls) == 2


def test_the_vlm_gets_recent_keyframes_oldest_first():
    seen = []
    c = Cascade(lambda f: f, lambda frames, i: seen.append(frames), "task", 0.3, 0.7)
    for t in range(40):
        c(0.9 if t == 39 else 0.0, {k: np.full((1, 1, 3), t) for k in OBS})
    assert [f["agentview_image"][0, 0, 0] for f in seen[0]] == [9, 19, 29, 39]


def test_no_vlm_calls_while_recovery_is_not_allowed():
    calls = []
    c = Cascade(lambda f: f, lambda frames, i: calls.append(1), "task", 0.3, 0.7)
    assert c(0.9, OBS, can_alarm=False) == (0.9, None)
    assert calls == []


def test_reset_clears_the_score_history_and_the_old_frames():
    class Score:
        total = 0

        def __call__(self, features):
            self.total += features
            return self.total

        def reset(self):
            self.total = 0

    seen = []
    c = Cascade(Score(), lambda frames, i: seen.append(len(frames)), "task", 1, 2)
    for _ in range(40):
        c(0.02, OBS)
    c.reset()
    assert c(5, OBS) == (5, "undiagnosed")
    assert seen == [1]  # frames from before the recovery would show the old failure


def test_reset_works_with_a_score_that_keeps_no_history():
    Cascade(lambda f: f, None, "task", 0.3, 0.7).reset()
