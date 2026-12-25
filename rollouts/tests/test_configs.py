import json

import numpy as np
import pytest

from diagnosis.labeler import Facts
from recovery.controller import CLOSE, OPEN
from rollouts import configs
from rollouts.run_rollouts import SETTINGS, parse_args, planned, run_settings
from rollouts.store import Episode

BASE = ["--tasks", "0", "--inits", "0", "--seeds", "7", "--out", "x"]


@pytest.fixture(autouse=True)
def no_m2_server(monkeypatch):
    """Stand in for M2 here: the real one needs its server running."""
    for name in ("diagnose", "make_sub_instruction"):
        monkeypatch.setitem(configs.SOURCES, name, ("needs_a_server", name))


class Sim:
    """An arm that follows its commands, enough to finish recovery moves."""

    def __init__(self):
        self.pos, self.gripper = np.array([0.0, 0, 1.0]), OPEN

    def obs(self):
        q = 0.04 if self.gripper == OPEN else 0.02
        image = np.zeros((2, 2, 3), np.uint8)
        return {"robot0_eef_pos": self.pos.copy(), "robot0_eef_quat": np.array([1.0, 0, 0, 0]),
                "robot0_gripper_qpos": np.array([q, -q]),
                "agentview_image": image, "robot0_eye_in_hand_image": image}

    def step(self, action):
        self.pos += 0.02 * np.asarray(action[:3])
        self.gripper = action[6]


def vla(obs, instruction):
    return np.array([0.2, 0, 0, 0, 0, 0, CLOSE]), np.ones((7, 4), np.float16)


def rollout(name, init=0, steps=520, instruction="task"):
    parts = configs.load_parts(name, probes=None, stand_ins=True)
    policy = configs.make_policy(parts, vla, instruction, Episode(name, 7, 0, init), every=100)
    sim = Sim()
    actions = []
    for _ in range(steps):
        action, _ = policy(sim.obs())
        sim.step(action)
        actions.append(action)
    return policy, np.stack(actions), configs.episode_info(policy)


def test_open_loop_is_the_plain_policy():
    _, actions, info = rollout("open_loop")
    np.testing.assert_array_equal(actions, np.tile(vla(None, None)[0], (520, 1)))
    assert info == {}


@pytest.mark.parametrize("name", [c for c in configs.CONFIGS if c not in ("open_loop", "oracle", "full")])
def test_every_closed_loop_configuration_recovers_and_logs_it(name):
    _, _, info = rollout(name)
    assert len(info["recoveries"]) == 2
    json.dumps(info)


@pytest.mark.parametrize("name", ["periodic", "m1_rewind", "backtrack"])
def test_baselines_always_rewind_and_never_use_the_vlm(name):
    _, _, info = rollout(name)
    assert {e["primitive"] for e in info["recoveries"]} == {"rewind"}
    assert info["vlm_calls"] == 0


def test_the_oracle_alarms_on_the_true_failure(monkeypatch):
    # The arm closes at once beside the soup and never holds it.
    rng = np.random.default_rng(0)

    def facts(env, gripper):
        return Facts(rng.normal(size=3) * 0.02, gripper > 0, {"soup": np.zeros(3)},
                     frozenset(), {"soup": False})

    monkeypatch.setattr(configs, "read_facts", facts)
    _, _, info = rollout("oracle", instruction="put both moka pots on the stove")
    assert [e["mode"] for e in info["recoveries"]] == ["grasp_miss"] * 2
    assert info["vlm_calls"] == 0
    json.dumps(info)


def test_the_vlm_system_uses_the_diagnosed_mode():
    _, _, info = rollout("full_vlm")
    assert info["vlm_calls"] > 0
    assert {e["mode"] for e in info["recoveries"]} <= set(configs.MODES)


def test_the_vlm_system_logs_thresholds_and_the_step_of_every_m2_call():
    policy, _, info = rollout("full_vlm")
    arrays = configs.episode_arrays(policy)
    assert (info["tau_low"], info["tau_high"]) == (80.0, 100.0)
    assert len(info["m2_calls"]) == info["vlm_calls"] > 0
    for call in info["m2_calls"]:
        assert arrays["score"][call["step"]] >= info["tau_low"]
    starts = {e["start"]: e["mode"] for e in info["recoveries"]}
    assert starts.items() <= {c["step"]: c["mode"] for c in info["m2_calls"]}.items()
    json.dumps(info)


@pytest.mark.parametrize("name", ["periodic", "m1_rewind", "backtrack"])
def test_baselines_log_every_step_but_no_m2_calls(name):
    policy, _, info = rollout(name)
    assert {len(v) for v in configs.episode_arrays(policy).values()} == {520}
    assert "m2_calls" not in info and ("tau_low" in info) == (name != "periodic")


def test_resume_offsets_are_paired_across_configurations_but_differ_between_episodes():
    a, b, c = rollout("backtrack")[0], rollout("full_vlm")[0], rollout("full_vlm", init=1)[0]
    assert a.rng.bit_generator.state == b.rng.bit_generator.state
    assert b.rng.bit_generator.state != c.rng.bit_generator.state


def test_missing_modules_are_an_error_unless_stand_ins_are_requested(monkeypatch):
    monkeypatch.setitem(configs.SOURCES, "diagnose", ("not_written_yet.client", "diagnose"))
    with pytest.raises(RuntimeError, match="not_written_yet.client"):
        configs.load_parts("full_vlm", probes="p", stand_ins=False)
    assert "diagnose" in configs.load_parts("full_vlm", probes="p", stand_ins=True).stand_ins


def test_a_broken_module_is_not_replaced_by_a_stand_in(tmp_path, monkeypatch):
    (tmp_path / "half_done.py").write_text("import a_missing_dependency")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setitem(configs.SOURCES, "diagnose", ("half_done", "diagnose"))
    with pytest.raises(ModuleNotFoundError, match="a_missing_dependency"):
        configs.load_parts("full_vlm", probes=None, stand_ins=True)


def test_stand_in_runs_are_stored_apart_from_real_ones():
    args = parse_args([*BASE, "--config", "full_vlm", "--stand-ins"])
    assert planned(args)[0].config == "full_vlm_stand_in"


def test_stall_prompt_runs_are_stored_apart_with_their_own_settings():
    plain = parse_args([*BASE, "--config", "oracle"])
    args = parse_args([*BASE, "--config", "oracle", "--stall-prompt"])
    assert planned(args)[0].config == "oracle_stall_prompt"
    on, off = (run_settings(a, configs.load_parts("oracle", stand_ins=True, stall_prompt=a.stall_prompt))
               for a in (args, plain))
    assert on["recovery"].pop("stall_prompt") and not off["recovery"].pop("stall_prompt")
    assert on == off


@pytest.mark.parametrize("name", ["open_loop", "periodic", "m1_rewind", "backtrack"])
def test_baselines_refuse_stall_prompt(name):
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--config", name, "--probes", "p", "--stall-prompt"])


def test_the_oracle_prompts_the_true_unfinished_goal_after_a_stall(monkeypatch):
    still = Facts(np.zeros(3), False, {"soup": np.zeros(3)}, frozenset(), {"soup": True}, goals_done=1)
    monkeypatch.setattr(configs, "read_facts", lambda env, gripper: still)
    monkeypatch.setattr(configs, "goals_done", lambda env: [False, True])
    seen = []
    parts = configs.load_parts("oracle", stand_ins=True, stall_prompt=True)
    task = "put both the cream cheese box and the butter in the basket"
    policy = configs.make_policy(parts, lambda obs, instruction: seen.append(instruction) or vla(obs, instruction),
                                 task, Episode("oracle", 7, 0, 0), every=100)
    sim = Sim()
    for _ in range(200):
        sim.step(policy(sim.obs())[0])
    assert policy.events[0]["prompt"] == "pick up the cream cheese box and put it in the basket"
    assert policy.events[0]["prompt"] in seen


def test_always_rewind_changes_only_the_recovery_of_the_oracle(monkeypatch):
    def facts(env, gripper):  # closes beside the soup and never holds it
        return Facts(rng.normal(size=3) * 0.02, gripper > 0, {"soup": np.zeros(3)},
                     frozenset(), {"soup": False})

    monkeypatch.setattr(configs, "read_facts", facts)
    events = []
    for always in (False, True):
        rng = np.random.default_rng(0)
        parts = configs.load_parts("oracle", always_rewind=always)
        policy = configs.make_policy(parts, vla, "put both moka pots on the stove", Episode("oracle", 7, 0, 0), 100)
        sim = Sim()
        for _ in range(200):
            sim.step(policy(sim.obs())[0])
        events.append(policy.events[0])
    plain, always = events
    assert (plain["primitive"], always["primitive"]) == ("re_approach", "rewind")
    assert (plain["mode"], plain["start"]) == (always["mode"], always["start"])


def test_always_rewind_is_stored_apart_and_only_for_the_oracle():
    args = parse_args([*BASE, "--config", "oracle", "--always-rewind"])
    assert planned(args)[0].config == "oracle_always_rewind"
    plain = run_settings(parse_args([*BASE, "--config", "oracle"]), configs.load_parts("oracle"))
    assert run_settings(args, configs.load_parts("oracle", always_rewind=True)) == {**plain, "always_rewind": True}
    for wrong in (["--config", "full_vlm", "--probes", "p"], ["--config", "backtrack", "--probes", "p"],
                  ["--config", "oracle", "--stall-prompt"], ["--config", "full", "--stall-prompt"]):
        with pytest.raises(SystemExit):
            parse_args([*BASE, *wrong, "--always-rewind"])


def test_always_rewind_changes_only_the_recovery_of_the_full_system():
    class Empty(Sim):
        def obs(self):
            closed = self.gripper == CLOSE
            return {**super().obs(), **({"robot0_gripper_qpos": np.array([0.0005, -0.0005])} if closed else {})}

    events = []
    for always in (False, True):
        parts = configs.load_parts("full", stand_ins=True, always_rewind=always)
        policy, sim = configs.make_policy(parts, vla, "task", Episode("full", 7, 0, 0), 100), Empty()
        for _ in range(200):
            sim.step(policy(sim.obs())[0])
        events.append(policy.events[0])
    plain, always = events
    assert (plain["primitive"], always["primitive"]) == ("re_approach", "rewind")
    assert (plain["mode"], plain["start"]) == (always["mode"], always["start"])
    args = parse_args([*BASE, "--config", "full", "--always-rewind"])
    assert planned(args)[0].config == "full_always_rewind"


def test_open_loop_settings_are_unchanged_so_started_runs_can_resume():
    args = parse_args(BASE)
    assert run_settings(args, configs.load_parts("open_loop")) == SETTINGS
    assert planned(args)[0].config == "open_loop"


def test_settings_change_when_a_probe_file_changes(tmp_path):
    args = parse_args([*BASE, "--config", "backtrack", "--probes", str(tmp_path)])
    parts = configs.load_parts("backtrack", stand_ins=True)
    (tmp_path / "taus.json").write_text("1")
    before = run_settings(args, parts)
    assert before == run_settings(args, parts) == json.loads(json.dumps(before))
    (tmp_path / "taus.json").write_text("2")
    assert run_settings(args, parts) != before


def test_configurations_with_m1_need_a_probe_folder():
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--config", "backtrack"])
    parse_args([*BASE, "--config", "periodic"])


@pytest.mark.parametrize("gripper, expected", [(CLOSE, ("grasp_miss", "re_approach")), (OPEN, ("no_progress", "rewind"))])
def test_the_full_system_diagnoses_from_the_sensors_and_picks_the_recovery(gripper, expected):
    def policy(obs, instruction):
        return np.array([0.2 if gripper == CLOSE else 0, 0, 0, 0, 0, 0, gripper]), np.ones((7, 4), np.float16)

    parts = configs.load_parts("full", stand_ins=True)
    wrapped, sim = configs.make_policy(parts, policy, "task", Episode("full", 7, 0, 0), 100), Sim()
    for _ in range(200):
        obs = sim.obs()
        if sim.gripper == CLOSE:
            obs["robot0_gripper_qpos"] = np.array([0.0005, -0.0005])  # nothing between the fingers
        sim.step(wrapped(obs)[0])
    info = configs.episode_info(wrapped)
    assert (info["recoveries"][0]["mode"], info["recoveries"][0]["primitive"]) == expected
    assert info["vlm_calls"] == 0 and "tau_low" not in info
    json.dumps(info)


def test_full_m1_also_rewinds_on_m1_alarms_and_logs_its_thresholds():
    _, _, info = rollout("full_m1")
    assert (info["recoveries"][0]["mode"], info["recoveries"][0]["primitive"]) == ("undiagnosed", "rewind")
    assert (info["tau_low"], info["tau_high"]) == (80.0, 100.0)


def test_full_needs_no_probes_and_freezes_the_sensor_rules():
    args = parse_args([*BASE, "--config", "full"])
    assert run_settings(args, configs.load_parts("full", stand_ins=True))["sensors"]["empty_width"] == 0.002
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--config", "full_m1"])
