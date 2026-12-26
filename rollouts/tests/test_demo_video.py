import json

import numpy as np
import pytest

from rollouts import demo_video as dv

RUN = dict(steps=100, success=True, recoveries=[
    dict(mode="grasp_miss", primitive="re_approach", start=20, end=40),
    dict(mode="no_progress", primitive="rewind", start=90, end=None)])


@pytest.mark.parametrize("t, text", [
    (0, "Running"), (19, "Running"), (20, "Alarm: grasp miss -> re-approach"), (39, "Alarm: grasp miss -> re-approach"),
    (40, "Running, 1 recovery"), (95, "Alarm: no progress -> rewind"), (100, "Success"), (130, "Success")])
def test_status_follows_the_episode(t, text):
    assert dv.status(RUN, t)[0] == text


def test_open_loop_has_no_recoveries():
    assert dv.status(dict(steps=5, success=False), 4)[0] == "Running"
    assert dv.status(dict(steps=5, success=False), 5)[0] == "Failed"


def test_find_takes_the_first_folder_with_both_files(tmp_path):
    clip = dv.CLIPS[0]
    for name in ("a", "b"):
        path = tmp_path / name / f"full/seed7/task{clip.task:02d}/init{clip.init:03d}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({}))
    path.with_suffix(".npz").touch()  # in a, the arrays are missing
    assert dv.find([tmp_path / "a", tmp_path / "b"], "full", clip) == path
    with pytest.raises(FileNotFoundError):
        dv.find([tmp_path / "a"], "full", clip)


def test_a_finished_episode_keeps_its_last_image(monkeypatch):
    monkeypatch.setattr(dv, "draw", lambda images, metas, configs, title, t, fonts: list(images))
    metas = [dict(steps=2, success=True), dict(steps=4, success=False)]
    shown = list(dv.frames([iter([1, 2, 3]), iter([10, 20, 30, 40])], metas, [], "", None))
    assert len(shown) == 4 + dv.HOLD
    assert shown[:5] == [[1, 10], [2, 20], [3, 30], [3, 40], [3, 40]]


def test_frame_sizes_suit_the_codec():
    assert dv.SIZE % 16 == 0 and (dv.HEADER + dv.SIZE + dv.FOOTER) % 16 == 0


def test_a_clip_is_skipped_if_missing_or_if_its_title_would_be_wrong(tmp_path, monkeypatch, capsys):
    clip = next(c for c in dv.CLIPS if c.name == "stall")
    for config in clip.expected:  # both failed, but full should have succeeded
        path = tmp_path / config / f"seed7/task{clip.task:02d}/init{clip.init:03d}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(success=False, steps=520)))
        path.with_suffix(".npz").touch()
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path), "--save", str(tmp_path / "v"), "--clips", "stall", "grasp"])
    with pytest.raises(SystemExit):
        dv.main()
    text = capsys.readouterr().out
    assert "SKIPPED stall: the outcomes do not fit" in text and "SKIPPED grasp" in text
