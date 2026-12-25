import json
import threading
import urllib.error

import numpy as np
import pytest

from diagnosis import client, server
from diagnosis.reprompt import FOLLOWED, SUB_GOALS, make_sub_instruction
from rollouts.configs import MODES

CHOICES = [client.NO_FAILURE, *client.MODES]
TASK = "put both the alphabet soup and the tomato sauce in the basket"


def frame(value=0):
    return {k: np.full((256, 256, 3), value, np.uint8) for k in client.CAMERAS}


class FakeM2:
    def __init__(self, tmp_path):
        self.raw, self.seen, self.log_file = "none", [], tmp_path / "calls.jsonl"
        self.server = server.make_server(0, tmp_path)
        self.server.answer = self.answer
        self.server.save_grid = lambda image, path: None  # needs Pillow

    def answer(self, image, prompt, choices):
        self.seen.append((image, prompt, choices))
        if isinstance(self.raw, Exception):
            raise self.raw
        return self.raw, 0.25

    def log(self):
        return [json.loads(line) for line in self.log_file.read_text().splitlines()]


@pytest.fixture
def m2(tmp_path, monkeypatch):
    fake = FakeM2(tmp_path)
    threading.Thread(target=fake.server.serve_forever, kwargs=dict(poll_interval=0.01), daemon=True).start()
    monkeypatch.setenv("M2_URL", f"http://127.0.0.1:{fake.server.server_port}")
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def test_modes_are_spelled_as_the_controller_expects():
    assert tuple(client.MODES) == MODES


@pytest.mark.parametrize("raw, expected", [
    ("grasp_miss", "grasp_miss"), (" Grasp miss.\n", "grasp_miss"), ("**in-grasp slip**", "in_grasp_slip"),
    ("None", "none"), ("", None), ("the gripper missed", None), ("grasp_miss or object_drop", None),
    ("not grasp_miss", None)])
def test_parsing_is_strict_but_ignores_case_and_punctuation(raw, expected):
    assert server.parse(raw, CHOICES) == expected


def test_a_negative_answer_that_shares_its_first_token_is_refused():
    def encode(text):  # splits at "_", like a tokenizer would
        return [text.split("_")[0]]
    assert server.first_tokens(encode, CHOICES)[0] == ["None", "none"]
    with pytest.raises(ValueError):
        server.first_tokens(encode, ["no_failure", "no_progress"])


def test_the_prompt_does_not_invite_a_no_which_would_count_as_no_progress():
    text = client.diagnosis_prompt(4, TASK).lower()
    assert "no failure" not in text and "has the robot" not in text


def test_the_grid_is_upright_with_time_to_the_right_and_the_wrist_below():
    frames = [frame(), frame()]
    frames[0]["agentview_image"][-1, -1] = 1  # upside down, so this is the top left corner
    frames[1]["robot0_eye_in_hand_image"][0, 0] = 2  # and this the bottom right one
    grid = client.make_grid(frames)
    assert grid.shape == (512, 512, 3)
    assert grid[0, 0, 0] == 1 and grid[-1, -1, 0] == 2 and np.count_nonzero(grid) == 6


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_the_server_gets_the_grid_and_the_right_times(m2, n):
    frames = [frame(i + 1) for i in range(n)]
    client.diagnose(frames, TASK)
    image, prompt, _ = m2.seen[0]
    np.testing.assert_array_equal(image, client.make_grid(frames))
    assert prompt.count("steps ago") == n - 1 and TASK in prompt


@pytest.mark.parametrize("raw, mode", [("wrong object", "wrong_object"), ("none", None), ("no idea", None)])
def test_diagnose_returns_a_mode_or_none_and_logs_the_answer(m2, raw, mode):
    m2.raw = raw
    assert client.diagnose([frame()], TASK) == mode
    row, = m2.log()
    assert row["raw"] == raw and row["p_not_first"] == 0.25 and row["kind"] == "diagnose" and row["ms"] >= 0
    assert (row["choice"] is None) == (raw == "no idea") == (m2.server.unreadable == 1)


def test_query_also_returns_the_failure_probability(m2):
    assert client.query([frame()], TASK)["p_failure"] == 0.25


def test_an_unreachable_server_is_an_error(monkeypatch):
    monkeypatch.setenv("M2_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(client, "TIMEOUT_S", 0.5)
    with pytest.raises(OSError):
        client.diagnose([frame()], TASK)


def test_a_slow_server_is_an_error(tmp_path, monkeypatch):
    silent = server.make_server(0, tmp_path)  # listens, never answers
    monkeypatch.setenv("M2_URL", f"http://127.0.0.1:{silent.server_port}")
    monkeypatch.setattr(client, "TIMEOUT_S", 0.2)
    with pytest.raises(OSError):
        client.diagnose([frame()], TASK)
    silent.server_close()


def test_a_failing_model_is_an_error(m2):
    m2.raw = RuntimeError("out of memory")
    with pytest.raises(urllib.error.HTTPError):
        client.diagnose([frame()], TASK)


@pytest.mark.parametrize("broken", ["grid", "calls.jsonl"])
def test_a_failed_log_write_still_answers_and_prints_the_row(m2, capfd, broken):
    def disk_full(image, path):
        raise OSError("No space left on device")
    if broken == "grid":
        m2.server.save_grid = disk_full
    else:
        m2.log_file.mkdir()  # so it cannot be opened for writing
    m2.raw = "grasp_miss"
    assert [client.diagnose([frame()], TASK) for _ in range(2)] == ["grasp_miss"] * 2
    assert m2.server.calls == 2
    out = capfd.readouterr().out
    assert out.count("LOG FAILED") == 2 and '"p_not_first": 0.25' in out


def test_the_server_refuses_to_log_to_an_unmounted_drive(monkeypatch):
    monkeypatch.setattr("sys.argv", ["server", "--log-dir", "/content/drive/MyDrive/x"])
    monkeypatch.setattr(server, "make_server", lambda *a: pytest.fail("created folders before the check"))
    with pytest.raises(RuntimeError, match="not mounted"):
        server.main()


@pytest.mark.parametrize("task", SUB_GOALS)
def test_every_task_gives_the_prompt_of_the_chosen_sub_goal_if_it_is_followed(m2, task):
    sub_instruction = make_sub_instruction(task)
    for i, (_, prompt) in enumerate(SUB_GOALS[task]):
        m2.raw = "AB"[i]
        expected = prompt if (task, i) in FOLLOWED else None
        assert sub_instruction("wrong_object", frame()) == expected  # frame() has images only
    if not SUB_GOALS[task]:
        assert sub_instruction("wrong_object", frame()) is None and m2.seen == []


def test_an_unreadable_sub_goal_keeps_the_task_prompt(m2):
    m2.raw = "both"
    assert make_sub_instruction(TASK)("wrong_placement", frame()) is None


def test_followed_only_names_existing_sub_goals():
    assert all(index < len(SUB_GOALS[instruction]) for instruction, index in FOLLOWED)


def test_there_are_ten_tasks_and_an_unknown_one_is_an_error():
    assert len(SUB_GOALS) == 10
    with pytest.raises(KeyError):
        make_sub_instruction("make coffee")
