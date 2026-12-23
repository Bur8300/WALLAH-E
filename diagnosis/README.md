# Diagnosis

`labeler.py` finds the six failure modes from the true simulator state, using only past
steps. The same rules label logged episodes (training and test labels for M2) and drive
the oracle. They read privileged state, so M1 and M2 must never use them.

Label finished episodes (no GPU, about 5 ms per step, resumes when rerun):

```
/content/venv/bin/python -m diagnosis.label --out /content/drive/MyDrive/wallah-e --tasks 0-3
```

This writes `labels/open_loop/seed7/task03/init012.json` with every failure in order: `mode`,
`onset` (when it went wrong), `step` (when the rule could tell) and `obj`. Labels are redone
if the rules change.

`oracle.py` waits 10 steps before alarming, in case the policy fixes its own mistake.

**Checked so far, on task 0 only:** two successful episodes, plus staged grasp misses, a drop,
a wrong placement, a wrong object and a frozen arm. `in_grasp_slip` only has unit tests.

**Known limits**
- The thresholds in `Rules` are first guesses, to be tuned on real failed episodes.
- A grasp more than 8 cm from the target is not counted as a miss.
- Successful episodes can contain failures that the policy corrected itself.
- Mistakes with drawers, doors and knobs have no mode of their own.
