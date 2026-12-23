# Diagnosis (M2)

Zero-shot Qwen3-VL-4B, asked by `Cascade` when M1 is suspicious. It runs as a separate
server because OpenVLA needs `transformers==4.40.1` and Qwen3-VL needs 4.57 or newer.
**Never upgrade the packages in `/content/venv`.**

Setup, once per Colab session, after `setup_openvla.sh`:

```bash
uv venv -p 3.10 /content/venv_m2
uv pip install --python /content/venv_m2/bin/python torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python /content/venv_m2/bin/python transformers==4.57.6 accelerate pillow numpy
```

Start it before the `full` configuration, and wait for `M2 ready`:

```bash
cd /content/WALLAH-E
nohup /content/venv_m2/bin/python -m diagnosis.server --log-dir /content/drive/MyDrive/wallah-e/m2_logs > /content/m2.log 2>&1 &
tail -f /content/m2.log
```

Check it on real images, with made-up M1 alarms:

```bash
/content/venv/bin/python -m rollouts.launch --workers 1 --tasks 7 --inits 0-1 --seeds 7 \
  --config full --stand-ins --out /content/drive/MyDrive/wallah-e-check
```

Look at `grids/` (upright, wrist below), at `raw` in `calls.jsonl` (labels only, no extra text), and at
whether `choice` varies. Then repeat with `--workers 4 --inits 2-5` and watch `nvidia-smi` for memory.

- **One server for all workers.** It answers one request at a time, on port 8765 (`M2_URL` overrides the address).
- **If the server is down, slow or failing, the worker crashes** instead of reading that as "no failure". Restart the server and rerun to resume.
- **`--stand-ins` no longer fakes M2**, since the module exists. `--config full --stand-ins` needs the server too.
- **Frozen once closed-loop runs start:** the model, both prompts and `SUB_GOALS`. Runs do not detect changes here.

**Log:** `calls.jsonl` in the log folder, one row per call. The first 20 grids of each start are saved in `grids/`.

| Field | Meaning |
|---|---|
| `kind` | `diagnose` or `sub_goal`. `vlm_calls` in the episode files counts only `diagnose` |
| `raw`, `choice` | The answer, and the label it was read as. `null` is unreadable, `none` is no failure |
| `p_not_first` | For `diagnose`, the failure probability. Use it for ROC-AUC. Unreliable where `choice` is `null`. No meaning for `sub_goal` |
| `ms`, `wait_ms` | Time to answer, and time queued behind other workers |
| `pid`, `time` | The worker and when it asked. There is no episode id, because `diagnose` is not given one |

For offline evaluation use `diagnosis.client.query(frames, instruction)`, which returns the probability as well as the mode.

**Re-prompting:** M2 picks the unfinished sub-goal, and `SUB_GOALS` gives the prompt. Tasks 5 (one
sub-goal) and 8 (two identical ones) keep the task prompt.

Tests (no GPU): `uv run --no-project --python 3.10 --with numpy --with pytest python -m pytest diagnosis`

## Prompt sensitivity

Checks whether OpenVLA can follow a sub-goal prompt at all. It does not need the M2 server.

```bash
/content/venv/bin/python -m diagnosis.prompt_sensitivity --workers 4 --out /content/drive/MyDrive/wallah-e-prompts
```

Tasks 0, 1 and 7 with 10 initial states each: the full instruction, and three phrasings of both
sub-goals. That is 210 episodes, at most about 2.6 hours at 7.4 steps/s. Rerun to resume.

- **Reached** means the goal was true at least once. Sub-goal prompts get 300 steps and stop when their
  goal is reached. The full instruction gets 520, because it may do the other object first.
- **In brackets:** reached within 150 steps, which is what re-prompting gets. Compare this between
  phrasings, not with the full instruction.
- **`v0`** is the phrasing in `SUB_GOALS`. If another one wins, change it there before the freeze.
- **First check:** `--tasks 7 --inits 0 --workers 1` with a separate `--out`.
