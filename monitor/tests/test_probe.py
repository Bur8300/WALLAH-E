import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from monitor import train
from monitor.data import Episode, load_ours, load_safe
from monitor.evaluate import auc_by_time, band_sweep, evaluate, matched, rewind_targets
from monitor.metrics import alarm_stats, peaks
from monitor.model import load_model
from monitor.probe import HALVES, Score, held_out, load_probe, pool
from rollouts.store import Episode as Key, Store

DIM = 8


def features(steps, seed=0):
    return np.random.default_rng(seed).normal(size=(steps, 7, DIM)).astype(np.float16)


@pytest.fixture
def probes(tmp_path):
    for i, name in enumerate(HALVES):
        torch.manual_seed(i)
        torch.save(train.Probe(DIM, 4, 4).state_dict(), tmp_path / f"probe_{name}.pt")
    (tmp_path / "thresholds.json").write_text(json.dumps(
        {"a": dict(tau_low=0.1, tau_high=0.2), "b": dict(tau_low=0.3, tau_high=0.4)}))
    return tmp_path


def test_scoring_step_by_step_equals_scoring_the_whole_episode(probes):
    x, score = features(50), Score(probes / "probe_a.pt")
    (batch,) = train.score_all(score.model, [Episode(0, 0, True, pool(x))])
    np.testing.assert_allclose([score(row) for row in x], batch, atol=1e-5)
    score.reset()
    assert score(x[0]) == pytest.approx(batch[0], abs=1e-5)


def test_the_probe_never_saw_the_initial_state(probes):
    for init in range(50):
        assert init not in HALVES[held_out(init)]
    assert load_probe(probes, 0)[1:] == (0.3, 0.4)
    assert load_probe(probes, 49)[1:] == (0.1, 0.2)


def test_fitting_and_calibration_stay_inside_their_half():
    for name, half in HALVES.items():
        fitting, calibration = train.split(name)
        assert sorted(fitting + calibration) == list(half) and len(calibration) == 8


def test_learns_failures_that_are_not_just_long_episodes():
    rng = np.random.default_rng(0)

    def episode(i):
        failed, x = i % 2, rng.normal(size=(30, DIM)).astype(np.float16)
        x[10:, 0] += 3 * failed
        return Episode(0, i, not failed, x)
    episodes = [episode(i) for i in range(80)]
    model = train.fit(episodes[:50], "cpu", components=DIM)
    scores = train.score_all(model, episodes[50:])
    assert train.auc(scores, episodes[50:]) > 0.95
    assert train.auc(scores, episodes[50:], first=10) < 0.8


def test_the_projection_standardizes_its_components():
    x = np.random.default_rng(0).normal(5, [[1, 2, 3, 4, 5, 6, 7, 8]], (400, DIM)).astype(np.float16)
    model = train.Probe(DIM, 3)
    with torch.no_grad():
        train.fit_projection(model, [Episode(0, 0, True, x)], "cpu")
        z = model.project(torch.from_numpy(x[::4]).float())
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-3)
    np.testing.assert_allclose(z.std(0), 1, atol=1e-2)


def test_loads_our_episodes_without_the_steps_recovery_drove(tmp_path):
    x = features(5)
    x[2] = np.nan
    arrays = dict(features=x, eef_pos=np.arange(15.0).reshape(5, 3))
    Store(tmp_path).save(Key("open_loop", 7, 4, 12), arrays, dict(success=False))
    (e,) = load_ours(tmp_path)
    assert (e.task, e.init, e.success, e.path) == (4, 12, False, "seed7/task04/init012")
    assert e.x.shape == (4, DIM) and e.eef_pos[2, 0] == 9


def test_loads_safe_rollouts(tmp_path):
    import pickle
    x = features(5)
    meta = dict(task_id=3, eposide_idx=9, episode_success=1)
    for name, hidden in (("list", [torch.from_numpy(h) for h in x]), ("tensor", torch.from_numpy(x))):
        (tmp_path / f"{name}.pkl").write_bytes(pickle.dumps(dict(meta, hidden_states=hidden)))
    for e in load_safe(tmp_path):
        assert (e.task, e.init, e.success) == (3, 9, True)
        np.testing.assert_allclose(e.x, pool(x), atol=1e-2)


def test_band_sweep_and_matched_false_alarms():
    rng = np.random.default_rng(0)
    failed = [i % 2 == 1 for i in range(200)]
    scores = [rng.random(100) * (1 if f else 0.9) for f in failed]
    calibration = peaks([rng.random(100) * 0.9 for _ in range(40)])
    rows = band_sweep(scores, failed, calibration)
    assert all(0 < r["m2_share"] <= 1 for r in rows)
    wide, narrow = rows[0], [r for r in rows if r["alpha_low"] == 0.2][0]
    assert wide["m2_share"] > narrow["m2_share"]
    assert alarm_stats(matched(scores, failed, 10), failed)["false_alarms"] == 10
    assert {r["alpha_high"] for r in band_sweep(scores, failed, calibration[:12])} == {0.1}  # too few for 0.05


def test_roc_auc_among_episodes_still_running_does_not_reward_length():
    # Scores only depend on time; successes end at 200 or 400 steps.
    scores = [np.linspace(0, 1, 520)[:n] for n in [520] * 40 + [200, 400] * 20]
    result = auc_by_time(scores, [True] * 40 + [False] * 40)
    assert result[260] == dict(all=0.75, still_running=0.5, n_still_running=60)
    assert np.isnan(result[520]["still_running"])


def test_rewind_targets_counts_alarms_without_a_safe_step():
    pos = np.stack([0.01 * np.arange(200), np.zeros(200), np.zeros(200)], axis=1)
    stopped = pos.copy()
    stopped[90:] = pos[90]
    late, early, none = np.zeros(200), np.zeros(200), np.zeros(200)
    late[150:] = 1                    # safe until the alarm
    early[20:], early[150:] = 0.5, 1  # last safe step 130 steps before the alarm
    found = rewind_targets([late, early, late, none], [pos, pos, stopped, pos], 0.3, 0.9)
    assert (found["alarms"], found["no_safe_step"], found["of_these_safe_but_too_close"]) == (3, 1, 0)
    still = np.zeros((200, 3))
    found = rewind_targets([late], [still], 0.3, 0.9)
    assert (found["no_safe_step"], found["of_these_safe_but_too_close"]) == (1, 1)


def test_each_probe_is_judged_only_on_its_own_scores_and_thresholds(probes):
    rng = np.random.default_rng(0)
    episodes = [Episode(0, i, i % 3 > 0, rng.normal(size=(80, DIM)).astype(np.float16),
                        np.cumsum(rng.normal(size=(80, 3)), 0)) for i in range(50)]
    for name in HALVES:
        model = load_model(probes / f"probe_{name}.pt")
        result, unseen, scores = evaluate(name, model, episodes, dict(tau_low=0.1, tau_high=0.2))
        assert result["episodes"] == 25 and not {e.init for e in unseen} & set(HALVES[name])
        cal = [e for e in episodes if e.init in train.split(name)[1] and e.success]
        assert result["calibration_successes"] == len(cal)
        for row in result["band_sweep"]:
            assert row["tau_low"] in [s.max() for s in train.score_all(model, cal)]
        json.dumps(result)
