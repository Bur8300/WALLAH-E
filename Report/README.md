# Report

`report.tex` is the source, in the IEEE conference template (`IEEEtran`). The limit is 5-8 pages.

```bash
uv run --no-project --with matplotlib python Report/make_figures.py   # Figure 2
cd Report && tectonic report.tex
```

`alarms_tasks0-9.json` holds the first alarm of each monitor in the 500 open-loop episodes of tasks 0-9
(seed 7, 150-step buffer): `sensor`, `m1_low` and `m1_high` are steps, `null` means no alarm.
