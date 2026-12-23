import json

import numpy as np
import pytest

from diagnosis import keyframes as kf
from diagnosis import m2_eval
from recovery.cascade import Cascade


def label(*failures, success=False, steps=200):
    return dict(success=success, steps=steps,
                failures=[dict(mode=m, onset=on, step=st, obj="soup") for m, on, st in failures])


@pytest.mark.parametrize("t", [0, 9, 10, 25, 30, 31, 200])
def test_the_frames_are_the_ones_the_cascade_would_send(t):
    sent = []
    c = Cascade(lambda f: f, lambda frames, i: sent.append([f["agentview_image"] for f in frames]), "task", .3, .7)
    for step in range(t + 1):
        c(0.9 if step == t else 0.0, dict.fromkeys(c.CAMERAS, step))
    assert sent == [kf.frame_steps(t)]


def test_each_mode_counts_once_per_episode_at_the_step_the_rule_could_tell():
    windows = kf.pick_windows(label(("grasp_miss", 50, 62), ("grasp_miss", 100, 112), ("object_drop", 150, 154)))
    assert windows == [(62, "grasp_miss"), (154, "object_drop")]


def test_a_failure_whose_images_also_show_the_one_before_is_left_out():
    assert kf.pick_windows(label(("grasp_miss", 50, 62), ("object_drop", 80, 84))) == [(62, "grasp_miss")]


def test_negatives_come_from_successes_before_anything_went_wrong():
    assert kf.pick_windows(label(success=True)) == [(25, None), (75, None), (125, None), (175, None)]
    windows = kf.pick_windows(label(("grasp_miss", 110, 122), success=True))
    assert windows == [(122, "grasp_miss"), (10, None), (30, None), (50, None), (70, None)]
    assert kf.pick_windows(label(("no_progress", 0, 40), success=True)) == [(40, "no_progress")]
    assert kf.pick_windows(label()) == []


def test_negatives_keep_away_from_a_mistake_that_may_already_show():
    for onset in range(120):
        steps = [t for t, mode in kf.pick_windows(label(("wrong_object", onset, onset), success=True)) if not mode]
        assert all(t < onset - kf.SPAN for t in steps)


def test_windows_are_redone_when_the_labels_or_the_way_of_picking_change(tmp_path, monkeypatch):
    def save(folder, **content):
        path = tmp_path / folder / "open_loop" / "seed7" / "task07" / "init000.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content))

    def stale():
        return len(kf.outdated(tmp_path, "open_loop", [7]))

    ep = label(("grasp_miss", 110, 122), success=True)
    save("labels", rules=dict(code="a"), **ep)
    assert stale() == 1
    save("keyframes", rules=dict(code="a"), windows=[dict(step=s, mode=m) for s, m in kf.pick_windows(ep)])
    assert stale() == 0
    monkeypatch.setattr(kf, "NEGATIVES", 6)
    assert stale() == 1
    monkeypatch.undo()
    save("labels", rules=dict(code="b"), **ep)
    assert stale() == 1
    monkeypatch.setattr("sys.argv", ["m2_eval", "--out", str(tmp_path), "--tasks", "7"])
    with pytest.raises(SystemExit, match="run diagnosis.keyframes"):
        m2_eval.main()


def test_a_rebuild_that_does_not_match_the_log_is_an_error():
    class Env:
        def set_init_state(self, state):
            return {"robot0_eef_pos": state}
    states = np.array([[0.0, 0, 0], [0.1, 0, 0]])
    assert kf.rebuild(Env(), states, states, 1)["robot0_eef_pos"][0] == 0.1
    with pytest.raises(RuntimeError, match="10.0 cm off"):
        kf.rebuild(Env(), states, np.zeros((2, 3)), 1)


def test_the_review_includes_rare_modes_and_no_negatives():
    windows = [dict(id=i, mode="grasp_miss") for i in range(50)] + [dict(id=99, mode="object_drop"),
                                                                    dict(id=100, mode=None)]
    picked = kf.pick_for_review(windows, 30)
    assert len(picked) == len({w["id"] for w in picked}) == 30
    assert 99 in [w["id"] for w in picked] and 100 not in [w["id"] for w in picked]
    assert len(kf.pick_for_review(windows, 500)) == 51


def test_roc_auc():
    assert m2_eval.roc_auc([1, 1, 0, 0], [.9, .8, .2, .1]) == 1
    assert m2_eval.roc_auc([1, 0], [.5, .5]) == 0.5
    assert m2_eval.roc_auc([1, 0, 0, 0], [.5, .1, .5, .9]) == 0.5
    assert np.isnan(m2_eval.roc_auc([1, 1], [.5, .6]))


def test_the_summary_separates_the_right_label_from_the_right_recovery():
    def row(mode, choice, p):
        return dict(mode=mode, choice=choice, p_failure=p, ms=100, step=50 if mode else 10)
    s = m2_eval.summarize([
        row("grasp_miss", "grasp_miss", .9), row("grasp_miss", "in_grasp_slip", .8),  # same recovery
        row("object_drop", "wrong_object", .7), row("object_drop", None, .3),  # wrong one, and unreadable
        row(None, "none", .1), row(None, "no_progress", .6)])
    assert (s["windows"], s["failures"], s["unreadable"]) == (6, 4, 1)
    assert s["mode_accuracy"] == 0.25 and s["recovery_accuracy"] == 0.5
    assert s["failure_f1"] == pytest.approx(2 * 3 / (4 + 4))
    assert s["roc_auc"] == 7 / 8 and s["roc_auc_from_step_alone"] == 1
    assert s["f1"][s["classes"].index("grasp_miss")] == pytest.approx(2 / 3)
    assert np.isnan(s["f1"][s["classes"].index("wrong_placement")])
    assert s["groups"] == ["none", "re_approach", "rewind", "re_prompt"]
    assert "grasp_miss" in m2_eval.report(s)
    json.dumps(s)


def test_answers_are_kept_when_a_run_stops_and_continues(tmp_path, monkeypatch):
    asked, path = [], tmp_path / "m2_eval" / "answers.json"
    windows = [dict(id=str(i), grid=i, n_frames=4, instruction="task") for i in range(5)]

    def query(grid, n_frames, instruction):
        if len(asked) == 3:
            raise OSError("server stopped")
        asked.append(grid)
        return dict(raw="none", choice="none", p_failure=.1, ms=5, mode=None)

    monkeypatch.setattr(m2_eval, "query_grid", query)
    monkeypatch.setattr(m2_eval, "SAVE_EVERY", 1)
    with pytest.raises(OSError):
        m2_eval.answer_all(windows, path, lambda g: g)
    monkeypatch.setattr(m2_eval, "query_grid", lambda *a: asked.append(a[0]) or dict(
        raw="none", choice="none", p_failure=.1, ms=5))
    assert len(m2_eval.answer_all(windows, path, lambda g: g)) == 5 and asked == [0, 1, 2, 3, 4]


def test_the_version_changes_with_the_server_code(tmp_path, monkeypatch):
    # Otherwise answers read by an older parser would be reused.
    before = m2_eval.version()
    (tmp_path / "server.py").write_text("# another parser")
    monkeypatch.setattr(m2_eval.server, "__file__", str(tmp_path / "server.py"))
    assert m2_eval.version() != before


def test_the_version_changes_with_the_prompt(monkeypatch):
    before = m2_eval.version()
    monkeypatch.setattr(m2_eval, "diagnosis_prompt", lambda n, task: "another prompt")
    assert m2_eval.version() != before
