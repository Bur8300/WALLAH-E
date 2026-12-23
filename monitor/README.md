# Monitor (M1)

A small MLP over OpenVLA's hidden states, reduced to 64 principal components, scores every policy step,
and the scores are averaged over about 10 steps. Labels and class balance follow SAFE.
`Periodic` is the blind baseline.

`Sensors` needs no model. It alarms when the arm stopped or the gripper closed on nothing, and says which.
Its limits were chosen on tasks 0-3 (seed 7, 200 episodes), so judge it on the other tasks.

There are two probes. Probe a saw initial states 0-24, probe b 25-49, and `load_probe`
returns the one that did not see the episode's initial state. Within each half, 8 of the
25 initial states are used only for the thresholds.

```bash
# Train and calibrate (GPU). Use --rollouts <out> to train on our open-loop episodes instead.
python -m monitor.train --safe /content/safe_data/2025_01_09 --probes <folder>
# Offline results, and the scores for the M1/M2 comparison
python -m monitor.evaluate --out /content/drive/MyDrive/wallah-e --probes <folder>
```

`--rollouts` needs all ten tasks to be comparable, and the probe is then tested on the
same episodes' other half. Say in the report which source was used.

Tests: `uv run --no-project --python 3.10 --with 'numpy<2' --with torch==2.7.1 --with pytest python -m pytest monitor`
