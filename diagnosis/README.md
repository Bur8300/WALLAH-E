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

Start it before the `full_vlm` configuration (or any `full` one with `--stall-prompt`), and wait for `M2 ready`:

```bash
cd /content/WALLAH-E
nohup /content/venv_m2/bin/python -m diagnosis.server --log-dir /content/drive/MyDrive/wallah-e/m2_logs > /content/m2.log 2>&1 &
tail -f /content/m2.log
```

Check it on real images, with made-up M1 alarms:

```bash
/content/venv/bin/python -m rollouts.launch --workers 1 --tasks 7 --inits 0-1 --seeds 7 \
  --config full_vlm --stand-ins --out /content/drive/MyDrive/wallah-e-check
```

Look at `grids/` (upright, wrist below), at `raw` in `calls.jsonl` (labels only, no extra text), and at
whether `choice` varies. Then repeat with `--workers 4 --inits 2-5` and watch `nvidia-smi` for memory.

- **One server for all workers.** It answers one request at a time, on port 8765 (`M2_URL` overrides the address).
- **If the server is down, slow or failing, the worker crashes** instead of reading that as "no failure". Restart the server and rerun to resume.
- **`--stand-ins` no longer fakes M2**, since the module exists. `--config full_vlm --stand-ins` needs the server too.
- **Frozen once closed-loop runs start:** the model, both prompts, `SUB_GOALS` and `FOLLOWED`. Runs do not detect changes here.

**Log:** `calls.jsonl` in the log folder, one row per call. The first 20 grids of each start are saved in `grids/`.
If a write fails, M2 still answers and the row goes to the server output instead (`LOG FAILED` in `/content/m2.log`).

| Field | Meaning |
|---|---|
| `kind` | `diagnose` or `sub_goal`. `vlm_calls` in the episode files counts only `diagnose` |
| `raw`, `choice` | The answer, and the label it was read as. `null` is unreadable, `none` is no failure |
| `p_not_first` | For `diagnose`, the failure probability. Use it for ROC-AUC. Unreliable where `choice` is `null`. No meaning for `sub_goal` |
| `ms`, `wait_ms` | Time to answer, and time queued behind other workers |
| `pid`, `time` | The worker and when it asked. There is no episode id, because `diagnose` is not given one |

For offline evaluation use `diagnosis.client.query(frames, instruction)`, which returns the probability as well as the mode.

**Re-prompting:** M2 picks the unfinished sub-goal, and `SUB_GOALS` gives the prompt, but only for the four
sub-goals in `FOLLOWED`: the first ones of tasks 1, 2, 4 and 6. OpenVLA reached the others within 150 steps
in fewer than 5 of 10 episodes, so they keep the task prompt. So do tasks 5 (one sub-goal) and 8 (two identical ones).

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

# Failure rules and oracle

`labeler.py` finds the six failure modes from the true simulator state, using only past
steps. The same rules label logged episodes (training and test labels for M2) and drive
the oracle. They read privileged state, so M1 and M2 must never use them.

Label finished episodes (no GPU, about 5 ms per step, resumes when rerun):

```
/content/venv/bin/python -m diagnosis.label --out /content/drive/MyDrive/wallah-e --tasks 0-3
```

This writes `labels/open_loop/seed7/task03/init012.json` with every failure in order: `mode`,
`onset` (when it went wrong), `step` (when the rule could tell) and `obj`. Labels are redone
if the rules change. The tool stops if the rebuilt arm is more than 5 mm from the logged one.

`oracle.py` alarms 60 steps after a failure began, in case the policy fixes its own mistake.
For re-prompting it takes the unfinished sub-goal from the simulator, so it does not need the M2 server.

**Tuned on 200 open-loop episodes** (tasks 0-3, seed 7, 116 successes). First oracle alarm per episode:

| | Before | After |
|---|---|---|
| Successful episodes with an alarm | 43 / 116 | 26 / 116 |
| Failed episodes with an alarm | 81 / 84 | 79 / 84 |

Initial states 0-24 and 25-49 improve alike, but both were used for tuning. Check tasks 4-9 before relying on it.
First label of the 84 failures: 52 `no_progress`, 26 `grasp_miss`, 1 `wrong_object`, 1 `object_drop`, 4 none.
Slips never occurred, so that rule is only checked on staged episodes.

**Known limits**
- A grasp more than 10 cm from the target is not counted as a miss.
- An arm that keeps moving, or a gripper that keeps opening and closing, can get no label (4 of 84 failures).
- Successful episodes can contain failures that the policy corrected itself.
- Mistakes with drawers, doors and knobs have no mode of their own.

# M2 evaluation

After labelling, extract what M2 would have seen (needs the GPU for rendering, not the M2 server):

```bash
/content/venv/bin/python -m diagnosis.keyframes --out /content/drive/MyDrive/wallah-e --tasks 7-9
```

- **Failures:** the first of each mode per episode, at `step`, with the frames 10, 20 and 30 steps before.
  One that follows another failure within 30 steps is left out, as its images show both.
- **No failure:** 4 windows per successful episode, spread over the time until 30 steps
  before its first failure starts, since a mistake can show before a rule dates it.
- **Check labels by eye:** `review_<rules>_tasks<...>/` has numbered sheets with 30 failures, taking turns
  between the modes. Fill in `review.csv`. It is never overwritten; new rules get a new folder.

Then, with the M2 server running, ask M2 about every window:

```bash
/content/venv/bin/python -m diagnosis.m2_eval --out /content/drive/MyDrive/wallah-e --tasks 7-9
```

This prints ROC-AUC, F1 and confusion matrices for the six modes and for the three recoveries, and saves
them in `m2_eval/<config>_<version>/`. The version changes with the prompt and with `server.py` (model,
parser, token limit). Restart the server after changing `server.py`; a new prompt needs no restart. Unreadable answers count as no failure, as they do in the cascade.

- **Compare `roc_auc` with `roc_auc_from_step_alone`.** Failures come later in an episode than the other
  windows, so the step number alone already separates them somewhat. M2 has to clearly beat it.
- M2 is asked exactly when a rule can tell. In the cascade M1 picks the moment, so expect lower scores there.

If the prompt was tuned on some tasks, report the others separately (`--tasks`), as unseen ones.
Windows from the same episode are not independent, so bootstrap over episodes for confidence intervals.
