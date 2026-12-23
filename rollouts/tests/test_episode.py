import numpy as np
import pytest

from rollouts.episode import require_gpu_renderer, run_episode


class CounterEnv:
    """Stands in for LIBERO: the state is the number of steps taken since reset."""

    def __init__(self, success_at=None):
        self.success_at, self.calls = success_at, []

    def _obs(self):
        return {"robot0_eef_pos": np.full(3, self.n, float), "robot0_eef_quat": np.zeros(4),
                "robot0_gripper_qpos": np.zeros(2)}

    def seed(self, seed):
        self.calls.append(("seed", seed))

    def reset(self):
        self.calls.append(("reset",))
        self.n = 0

    def set_init_state(self, state):
        self.calls.append(("init", state))
        return self._obs()

    def get_sim_state(self):
        return np.array([self.n], float)

    def step(self, action):
        self.n += 1
        return self._obs(), 0.0, self.n == self.success_at, {}


def policy(obs):
    return np.full(7, obs["robot0_eef_pos"][0]), np.zeros((7, 4), np.float16)


def run(env, **kw):
    return run_episode(env, "s0", policy, seed=8, max_steps=5, wait_steps=2, **kw)


def test_failed_episode_uses_the_full_step_budget_after_settling():
    arrays, meta = run(CounterEnv())
    assert meta["success"] is False
    assert meta["steps"] == 5
    assert arrays["features"].shape == (5, 7, 4)


def test_episode_stops_at_success():
    arrays, meta = run(CounterEnv(success_at=5))
    assert meta["success"] is True
    assert meta["steps"] == 3 == len(arrays["actions"])


def test_logged_state_is_the_one_the_action_was_chosen_from():
    arrays, _ = run(CounterEnv())
    np.testing.assert_array_equal(arrays["sim_states"][:, 0], [2, 3, 4, 5, 6])
    np.testing.assert_array_equal(arrays["actions"][:, 0], arrays["sim_states"][:, 0])
    np.testing.assert_array_equal(arrays["eef_pos"][:, 0], arrays["sim_states"][:, 0])


def test_the_state_after_the_last_action_is_saved():
    arrays, _ = run(CounterEnv(success_at=5))
    assert arrays["sim_states"][-1, 0] == 4 and arrays["final_sim_state"][0] == 5


def test_environment_is_reseeded_before_every_reset():
    env = CounterEnv()
    run(env)
    run(env)
    assert env.calls == [("seed", 8), ("reset",), ("init", "s0")] * 2


@pytest.mark.parametrize("name", ["llvmpipe (LLVM 20.1.2, 256 bits)", "softpipe"])
def test_cpu_rendering_is_refused(name):
    # It changes the images enough to change the policy's actions.
    with pytest.raises(RuntimeError, match="CPU"):
        require_gpu_renderer(name)


def test_gpu_rendering_is_accepted():
    require_gpu_renderer("NVIDIA A100-SXM4-40GB/PCIe/SSE2")
