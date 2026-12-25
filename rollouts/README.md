# Rollouts

Runs OpenVLA on LIBERO-Long and saves every episode as it finishes.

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

**Configurations** (`--config`, default `open_loop`)

| Name | Trigger | Recovery | Needs |
|---|---|---|---|
| `open_loop` | none | none | |
| `periodic` | every `--every` steps (default 100) | fixed-length rewind | `Periodic`, `rewind_fixed` |
| `m1_rewind` | M1 | fixed-length rewind | `load_probe`, `rewind_fixed` |
| `backtrack` | M1 | rewind to the last safe step | `load_probe`, `make_rewind` |
| `full` | robot sensors | by failure mode | `make_rewind`, `make_sub_instruction` |
| `full_m1` | robot sensors, or M1 above `tau_high` | by failure mode | also `load_probe` |
| `full_vlm` | M1 -> M2, as proposed | by failure mode | `load_probe`, `make_rewind`, `diagnose`, `make_sub_instruction` |
| `oracle` | true simulator state | by failure mode | `make_rewind` |

Module paths are in `SOURCES` in `configs.py`.

- **M1:** configurations that use it need `--probes <folder>`.
- **Testing before a module exists:** add `--stand-ins`. Missing modules are faked, with
  made-up alarms, and episodes go to `<config>_stand_in/`. Never report these.
- **Robot sensors** (`monitor/sensors.py`): the arm stopped for 60 steps, or the gripper closed on nothing. They replace the
  zero-shot VLM in `full`, which could not tell failures from normal steps.
- **`--stall-prompt`** (`full`, `full_m1`, `full_vlm` and `oracle` only; all but `oracle` need the M2 server for it): after rewinding from a stall, continue with the
  sub-goal prompt for 150 steps. Saved to `<config>_stall_prompt/`, so both versions can be compared.
  Only the first sub-goals of tasks 1, 2, 4 and 6 have a prompt that OpenVLA follows. Otherwise the task prompt stays.
- **`--always-rewind`** (`full`, `full_m1` and `oracle` only): the same detection, timing and limits, but every recovery is a rewind that
  is not told the failure mode. Saved to `<config>_always_rewind/`. Against the plain `oracle`, this shows what choosing
  the recovery by failure mode adds, without the mistakes of M1 and M2.
  With `full`, it also shows what the trigger adds: against `backtrack`, only the alarms and the steps they call safe differ.
- **Frozen settings:** a run refuses to resume if `RecoveryConfig`, `--every`, the sensor rules, the
  oracle's thresholds or any probe file changed. Changes to code or to M2 are not detected, only the commit is saved.
- **Saved per episode:** `recoveries` (mode, primitive, score, start, end, and `prompt` if a sub-goal was asked for),
  `vlm_calls`, `tau_low` and `tau_high`. For `full_vlm` also `m2_calls` (step, mode, time, ms); `pid` and `time`
  find the raw answer and probability in the M2 server's `calls.jsonl`. Keep that file on Drive.
  `features` are NaN on steps where recovery drove the arm.

Each episode is `open_loop/seed7/task03/init012.json` (result, timing, commit,
GPU) plus an `.npz` with one row per step:

| Array | Shape | Notes |
|---|---|---|
| `features` | (T, 7, 4096) | Same layout as `hidden_states` in SAFE's released rollouts |
| `actions` | (T, 7) | As sent to the simulator |
| `sim_states` | (T, n) | State before each action; use it to re-render keyframes and label failures |
| `eef_pos`, `eef_quat`, `gripper_qpos` | (T, 3), (T, 4), (T, 2) | Robot state before each action |
| `final_sim_state` | (n,) | State after the last action. Not in episodes recorded before 24.12 |
| `score` | (T,) | Closed loop only: the monitor's score, NaN while recovery drove the arm |
| `recovering`, `sub_prompt` | (T,) | Closed loop only: recovery chose the action; the policy had a sub-goal prompt |

**Results:** `rollouts/stats.py` gives success rates with 95% bootstrap intervals, exact McNemar tests, recovery counts and
three figures. It needs no GPU, and works on unfinished runs: every comparison uses only the episodes both sides have.

```bash
python -m rollouts.stats --out /content/drive/MyDrive/wallah-e <other folders> --save /content/drive/MyDrive/wallah-e-stats
```

- Give the folder of everyone whose runs should count. The same episode in two folders is an error.
- Read the `CHECK` lines at the end: missing episodes, mixed code versions, different settings, or another GPU than open loop.

Tests (no GPU): `uv run --no-project --python 3.10 --with numpy --with pytest python -m pytest rollouts`
