"""Figure 1 of the report: when each monitor first alarms in failed episodes.

    uv run --no-project --with matplotlib python Report/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
MONITORS = [("sensor", "Sensors", "#257de0"), ("m1_low", r"M1, $\tau_{low}$", "#f47230"),
            ("m1_high", r"M1, $\tau_{high}$", "#00b894")]
LABEL_AT = {"0-3": {"sensor": 96, "m1_low": 80, "m1_high": 53}, "4-9": {"sensor": 95, "m1_low": 80, "m1_high": 62}}

episodes = json.loads((HERE / "alarms_tasks0-9.json").read_text())
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#999999",
                     "text.color": "#191919", "axes.labelcolor": "#444444", "xtick.color": "#444444",
                     "ytick.color": "#444444", "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(7, 2.5), sharey=True)
for ax, (name, tasks) in zip(axes, {"0-3": range(4), "4-9": range(4, 10)}.items()):
    rows = [e for e in episodes if e["task"] in tasks]
    failed = [e for e in rows if not e["success"]]
    ok = [e for e in rows if e["success"]]
    for key, label, color in MONITORS:
        steps = sorted(e[key] for e in failed if e[key] is not None)
        y = [100 * i / len(failed) for i in range(len(steps) + 1)]
        ax.step([0, *steps, 520], [*y, y[-1]], where="post", color=color, lw=2, label=label)
        false = sum(e[key] is not None for e in ok)
        ax.text(528, LABEL_AT[name][key], f"{label}\n{false}/{len(ok)} false", fontsize=7, va="center")
    seen = " (sensor limits tuned here)" if name == "0-3" else " (not used for tuning)"
    ax.set_title(f"Tasks {name}{seen}", fontsize=8, loc="left")
    ax.set(xlim=(0, 520), ylim=(0, 103), xlabel="Step in the episode", xticks=range(0, 521, 130))
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Failures with an alarm so far (%)")
axes[0].legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.4)
fig.tight_layout(w_pad=3.5)
fig.savefig(HERE / "fig_alarms.pdf", bbox_inches="tight")
