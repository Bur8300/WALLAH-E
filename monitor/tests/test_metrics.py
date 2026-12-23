import numpy as np
import pytest

from monitor.metrics import alarm_stats, arm_stopped, conformal_tau, first_above, m2_calls, peaks, roc_auc
from recovery.cascade import Cascade


def test_roc_auc():
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1
    assert roc_auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert roc_auc([3, 2, 1], [0, 1, 0]) == 0.5
    assert np.isnan(roc_auc([1, 2], [1, 1]))


def test_conformal_tau_is_the_right_order_statistic():
    values = np.random.default_rng(0).permutation(np.arange(1, 40))  # n = 39
    assert conformal_tau(values, 0.05) == 38
    assert conformal_tau(values, 0.30) == 28
    with pytest.raises(ValueError, match="too few"):
        conformal_tau(values[:10], 0.05)


def test_conformal_tau_keeps_false_alarms_near_alpha():
    rng = np.random.default_rng(0)
    rates = [(rng.random(200) > conformal_tau(rng.random(60), 0.1)).mean() for _ in range(300)]
    assert np.mean(rates) == pytest.approx(0.1, abs=0.01)


def test_alarm_stats():
    scores = [np.array(s) for s in ([0, 1, 0], [0, 0, 0], [0, 0, 1], [1, 0, 0])]
    alarms = first_above(scores, 0.5)
    assert alarms == [1, None, 2, 0]
    stats = alarm_stats(alarms, [True, True, True, False])
    assert (stats["caught"], stats["failures"], stats["false_alarms"], stats["successes"]) == (2, 3, 1, 1)
    assert stats["f1"] == pytest.approx(2 / 3) and stats["median_step"] == 1.5
    assert peaks([np.array([0, 1, 5])], 2).tolist() == [1]


def test_arm_stopped_needs_60_still_steps():
    x = np.concatenate((0.01 * np.arange(50), np.full(100, 0.49)))
    pos = np.stack([x, 0 * x, 0 * x], axis=1)
    assert arm_stopped(pos) in (48 + 60, 49 + 60)  # step 48 is 1 cm from the stop, up to rounding
    assert arm_stopped(pos[:100]) is None


@pytest.mark.parametrize("seed", range(5))
def test_m2_calls_match_the_cascade(seed):
    scores = np.clip(np.random.default_rng(seed).normal(0.4, 0.2, 200), 0, 1)
    steps = iter(scores)
    cascade = Cascade(lambda features: next(steps), lambda frames, instruction: None, "", 0.4, 0.8)
    obs = dict.fromkeys(Cascade.CAMERAS)
    for _ in scores:
        if cascade(None, obs)[1]:
            break
    assert m2_calls(scores, 0.4, 0.8) == cascade.vlm_calls > 0
