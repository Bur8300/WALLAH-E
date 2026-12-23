# Rollouts

Runs OpenVLA on LIBERO-Long and saves every episode as it finishes. Only the
plain policy (`open_loop`) exists so far.

On Colab: mount Drive, clone this repo to `/content/WALLAH-E`, run
`pilot_experiments/setup_openvla.sh`, then:

```
cd /content/WALLAH-E
/content/venv/bin/python -m rollouts.launch --workers 4 --tasks 0-3 --out /content/drive/MyDrive/wallah-e
```

- **Defaults:** initial states 0-49, seeds 7 and 8, so 100 episodes per task.
- **Splitting:** each person takes different tasks (0-3, 4-6, 7-9). To merge,
  copy the `open_loop/` folders together.
- **Resuming:** rerun the same command. Finished episodes are skipped.
- **GPU:** use an 80 GB A100 (Colab: A100 with High-RAM) with 4 workers, about 7.4 steps/s.
  A 40 GB A100 fits 2 workers, about 4.8 steps/s. All paired runs must use the same GPU type.
- **Drive space:** up to 30 MB per episode.
- **Rendering:** must be on the GPU. The worker refuses CPU rendering, because it
  changes the policy's actions. Do not mix in episodes recorded without this check.
- **First check:** `--workers 1 --tasks 0 --inits 0-1 --seeds 7`, with a separate `--out`.

Each episode is `open_loop/seed7/task03/init012.json` (result, timing, commit,
GPU) plus an `.npz` with one row per step:

| Array | Shape | Notes |
|---|---|---|
| `features` | (T, 7, 4096) | Same layout as `hidden_states` in SAFE's released rollouts |
| `actions` | (T, 7) | As sent to the simulator |
| `sim_states` | (T, n) | State before each action; use it to re-render keyframes and label failures |
| `eef_pos`, `eef_quat`, `gripper_qpos` | (T, 3), (T, 4), (T, 2) | Robot state before each action |

Tests (no GPU): `uv run --no-project --python 3.10 --with numpy --with pytest python -m pytest rollouts`
