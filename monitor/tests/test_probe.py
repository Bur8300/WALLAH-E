import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from monitor import train
from monitor.data import Episode, load_ours, load_safe
from monitor.evaluate import band_sweep, matched
from monitor.metrics import alarm_stats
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
    rows = band_sweep(scores, [i % 50 for i in range(200)], failed)
    assert all(0 < r["m2_share"] <= 1 for r in rows)
    wide, narrow = rows[0], [r for r in rows if r["alpha_low"] == 0.1][0]
    assert wide["m2_share"] > narrow["m2_share"]
    assert alarm_stats(matched(scores, failed, 10), failed)["false_alarms"] == 10
