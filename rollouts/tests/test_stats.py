import json

import numpy as np
import pytest

from rollouts.stats import analyse, bootstrap, compare, load, mcnemar, report, settings_warnings


def episode(success, seed=7, task=0, init=0, **more):
    return dict(seed=seed, task=task, init=init, success=success, wall_s=60.0, gpu="A100", commit="abc", **more)


def run(wins, task=0, **more):
    return {(7, task, i): episode(w, task=task, init=i, **more) for i, w in enumerate(wins)}


def write(root, config, metas):
    for (seed, task, init), meta in metas.items():
        path = root / config / f"seed{seed}" / f"task{task:02d}" / f"init{init:03d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta))


@pytest.mark.parametrize("b, c, p", [(0, 0, 1.0), (5, 5, 1.0), (0, 6, 2 / 64), (1, 9, 22 / 1024), (9, 1, 22 / 1024)])
def test_mcnemar_is_the_exact_binomial_test(b, c, p):
    assert mcnemar(b, c) == pytest.approx(p)


def test_only_shared_episodes_are_compared():
    r = compare(run([1, 1, 0]), run([0, 1, 1, 1, 1]))
    assert (r["n"], r["gained"], r["lost"], r["diff"]) == (3, 1, 1, 0)
    assert compare(run([1]), run([1], task=1)) is None


def test_the_interval_matches_theory_and_keeps_the_tasks_fixed():
    low, high = bootstrap([1] * 50 + [0] * 50, [0] * 100)
    assert (low, high) == pytest.approx((0.402, 0.598), abs=0.02)
    # One task always solved and one never: the mix is fixed, so nothing varies.
    assert bootstrap([1] * 50 + [0] * 50, [0] * 50 + [1] * 50) == [0.5, 0.5]


def test_an_unfinished_run_is_compared_with_open_loop_on_its_own_episodes():
    recovery = [dict(mode="no_progress", primitive="rewind")]
    s = analyse({"open_loop": run([0, 0, 1, 1, 1, 1]), "full": run([1, 0], recoveries=recovery)})
    full = s["configs"]["full"]
    assert (full["vs_open_loop"]["other"], full["vs_open_loop"]["diff"], full["gain_per_recovery"]) == (0, 0.5, 0.5)
    assert full["first_recovery"] == [dict(mode="no_progress", primitive="rewind", episodes=2, succeeded=1)]
    assert "full misses 4 of the 6 open-loop episodes" in s["warnings"] and "misses 4" in report(s)


def test_share_of_the_oracle_gain():
    s = analyse({"open_loop": run([0, 0, 0, 1]), "full": run([1, 0, 0, 1]), "oracle": run([1, 1, 0, 1])})
    assert s["oracle_ceiling"]["share"] == 0.5


def test_a_different_gpu_is_reported():
    other = {k: {**m, "gpu": "L4"} for k, m in run([1]).items()}
    assert any("L4" in w for w in analyse({"open_loop": run([1]), "full": other})["warnings"])


def test_folders_are_joined_and_stand_ins_and_other_seeds_are_skipped(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write(a, "open_loop", run([1, 0]))
    write(b, "open_loop", {**run([1], task=4), (8, 4, 0): episode(True, 8, 4)})
    write(b, "full_stand_in", run([1]))
    write(b / "labels", "open_loop", run([1]))
    runs = load([a, b], [7])
    assert {c: len(r) for c, r in runs.items()} == {"open_loop": 3}
    with pytest.raises(SystemExit, match="two folders"):
        load([a, a], [7])


def test_the_planned_pairs_are_compared_and_reported():
    s = analyse({"open_loop": run([0, 0, 0]), "full_always_rewind": run([0, 0, 1]), "full": run([1, 1, 1])})
    [pair] = s["pairs"]
    assert (pair["a"], pair["b"], pair["gained"], pair["lost"]) == ("full", "full_always_rewind", 2, 0)
    assert "gained 2, lost 0, p = 0.500, 3 episodes" in report(s)


def test_rq2_is_also_reported_for_episodes_with_a_missed_grasp():
    def runs(wins, modes):
        return {(7, 0, i): episode(w, init=i, recoveries=[dict(mode=m, primitive="rewind") for m in ms])
                for i, (w, ms) in enumerate(zip(wins, modes))}
    stall, miss = ["no_progress"], ["no_progress", "grasp_miss"]
    s = analyse({"full": runs([1, 1, 1, 0], [miss, stall, [], stall]),
                 "full_always_rewind": runs([0, 0, 1, 1], [miss, stall, miss, stall])})
    m = s["rq2_after_grasp_miss"]
    assert (s["pairs"][0]["n"], m["n"], m["gained"], m["lost"]) == (4, 2, 1, 0)
    assert "grasp_miss recovery in either: +50.0" in report(s)


def test_different_settings_are_reported(tmp_path):
    def save(folder, config, steps, **more):
        path = tmp_path / folder / config / "settings.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(max_steps=520, recovery=dict(buffer_steps=steps, **more))))
    save("a", "full", 150, stall_prompt=False)
    save("a", "oracle_stall_prompt", 150, stall_prompt=True)
    folders, configs = [tmp_path / "a", tmp_path / "b"], ["full", "oracle_stall_prompt"]
    assert settings_warnings(folders, configs) == []
    save("b", "full", 100)
    [warning] = settings_warnings(folders, configs)
    assert "recovery.buffer_steps" in warning and "100 in" in warning and "150 in" in warning
    (tmp_path / "b/full/settings.json").unlink()
    assert "missing" in settings_warnings(folders, configs)[0]
