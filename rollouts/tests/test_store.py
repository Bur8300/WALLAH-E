import json

import numpy as np
import pytest

from rollouts import store
from rollouts.store import Episode, Store

EP = Episode("open_loop", seed=7, task=3, init=12)
ARRAYS = {"features": np.ones((2, 7, 4), dtype=np.float16)}


def test_parse_ranges_mixes_ranges_and_single_values():
    assert store.parse_ranges("0-3,7") == [0, 1, 2, 3, 7]


@pytest.mark.parametrize("bad", ["", "3-1", "a", "1,,2"])
def test_parse_ranges_rejects_malformed_specs(bad):
    with pytest.raises(ValueError):
        store.parse_ranges(bad)


def test_shards_cover_every_episode_exactly_once():
    eps = store.plan("open_loop", seeds=[7, 8], tasks=[0, 1, 2], inits=range(5))
    assert len(set(eps)) == 30
    shards = [store.shard(eps, i, 4) for i in range(4)]
    assert sum(shards, []) == eps
    assert max(map(len, shards)) - min(map(len, shards)) <= 1


def test_saved_episode_is_done_and_readable(tmp_path):
    s = Store(tmp_path)
    s.save(EP, ARRAYS, {"success": True, "steps": 2})
    assert s.is_done(EP)
    np.testing.assert_array_equal(np.load(s.arrays_path(EP))["features"], ARRAYS["features"])
    [row] = s.results("open_loop")
    assert (row["seed"], row["task"], row["init"], row["success"]) == (7, 3, 12, True)


def test_pending_skips_only_finished_episodes(tmp_path):
    s = Store(tmp_path)
    other_seed = EP._replace(seed=8)
    s.save(EP, ARRAYS, {"success": True})
    assert s.pending([EP, other_seed]) == [other_seed]


def test_episode_interrupted_while_saving_is_rerun(tmp_path, monkeypatch):
    s = Store(tmp_path)

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(store.json, "dumps", killed)
    with pytest.raises(KeyboardInterrupt):
        s.save(EP, ARRAYS, {"success": True})
    monkeypatch.undo()
    assert s.pending([EP]) == [EP]
    s.save(EP, ARRAYS, {"success": True})
    assert s.is_done(EP)


def test_resuming_with_different_settings_is_refused(tmp_path):
    s = Store(tmp_path)
    s.check_settings("open_loop", {"max_steps": 520})
    s.check_settings("open_loop", {"max_steps": 520})
    with pytest.raises(ValueError, match="max_steps"):
        s.check_settings("open_loop", {"max_steps": 600})


def test_drive_output_requires_a_mounted_drive():
    with pytest.raises(RuntimeError, match="not mounted"):
        store.require_drive_mounted("/content/drive/MyDrive/x", ismount=lambda p: False)
    store.require_drive_mounted("/content/drive/MyDrive/x", ismount=lambda p: True)
    store.require_drive_mounted("/content/out", ismount=lambda p: False)
