"""One LIBERO episode, independent of the policy that drives it."""
import time

import numpy as np

SETTLE_ACTION = [0, 0, 0, 0, 0, 0, -1]


def run_episode(env, init_state, policy, seed, max_steps, wait_steps):
    """policy(obs) -> (env-ready 7-d action, features). Returns (arrays, meta)."""
    # LIBERO draws from global random state on reset. Reseeding every time makes
    # an episode the same whether or not others ran before it in this process.
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(wait_steps):  # objects drop and settle
        obs, _, _, _ = env.step(SETTLE_ACTION)

    log = {k: [] for k in ("features", "actions", "sim_states", "eef_pos", "eef_quat", "gripper_qpos")}
    done, policy_s, start = False, 0.0, time.time()
    while not done and len(log["actions"]) < max_steps:
        log["sim_states"].append(np.array(env.get_sim_state()))
        for key in ("eef_pos", "eef_quat", "gripper_qpos"):
            log[key].append(np.array(obs[f"robot0_{key}"]))
        t0 = time.time()
        action, features = policy(obs)
        policy_s += time.time() - t0
        log["actions"].append(np.array(action))
        log["features"].append(features)
        obs, _, done, _ = env.step(list(action))

    steps = len(log["actions"])
    meta = dict(success=bool(done), steps=steps, wall_s=round(time.time() - start, 2),
                policy_ms=round(1000 * policy_s / steps, 1))
    arrays = {k: np.stack(v) for k, v in log.items()}
    arrays["final_sim_state"] = np.array(env.get_sim_state())  # after the last action
    return arrays, meta


def require_gpu_renderer(name):
    """CPU and GPU rendering give different images, and so different actions."""
    if any(cpu in name.lower() for cpu in ("llvmpipe", "softpipe", "swrast")):
        raise RuntimeError(f"rendering on the CPU ({name}); rerun setup_openvla.sh to enable NVIDIA EGL")
