"""Success rates, paired tests and figures for the closed-loop runs. No GPU needed.

    python -m rollouts.stats --out /content/drive/MyDrive/wallah-e [more folders] --save <folder>

Give the folder of everyone whose runs should be included. Runs may be unfinished: every
comparison uses only the episodes that both sides have. Writes stats.txt, stats.json,
success.png, pairs.png and tasks.png.
"""
import argparse
import json
import os
import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from rollouts.store import parse_ranges

BASE = "open_loop"
NAMES = {  # in the order of the tables and figures
    "open_loop": "Open loop", "periodic": "Periodic rewind", "m1_rewind": "M1 + fixed rewind",
    "backtrack": "M1 + backtrack", "full_always_rewind": "Sensors + always rewind", "full": "Sensors + recovery by mode",
    "full_stall_prompt": "Sensors + by mode + stall prompt", "full_m1_always_rewind": "Sensors or M1 + always rewind",
    "full_m1": "Sensors or M1 + by mode", "full_m1_stall_prompt": "Sensors or M1 + by mode + stall prompt",
    "full_vlm": "M1 + VLM + by mode", "full_vlm_stall_prompt": "M1 + VLM + by mode + stall prompt",
    "oracle_always_rewind": "Oracle + always rewind", "oracle": "Oracle + recovery by mode",
    "oracle_stall_prompt": "Oracle + by mode + stall prompt",
}
PAIRS = [  # (ours, compared with, what the difference shows). The first one answers RQ2.
    ("full", "full_always_rewind", "choosing the recovery by failure mode (RQ2)"),
    ("oracle", "oracle_always_rewind", "the same, with perfect detection"),
    ("full_always_rewind", "backtrack", "sensors instead of M1 as the trigger"),
    ("full", "backtrack", "both together"),
    ("full_m1", "full", "adding M1 to the sensors"),
    ("full_stall_prompt", "full", "the sub-goal prompt after a stall"),
    ("oracle_stall_prompt", "oracle", "the same, with perfect detection"),
]
N_BOOT = 10_000


def load(folders, seeds):
    """{config: {(seed, task, init): meta}} over all folders."""
    runs, origin = {}, {}
    for folder in folders:
        for path in sorted(Path(folder).glob("*/seed*/task*/init*.json")):
            config = path.parts[-4]
            if config.endswith("_stand_in"):
                continue  # made-up alarms
            meta = json.loads(path.read_text())
            key = meta["seed"], meta["task"], meta["init"]
            if meta["seed"] not in seeds:
                continue
            if key in runs.setdefault(config, {}):
                sys.exit(f"The same episode is in two folders:\n{origin[config, key]}\n{path}")
            runs[config][key], origin[config, key] = meta, path
    return {c: runs[c] for c in sorted(runs, key=lambda c: (list(NAMES).index(c) if c in NAMES else 99, c)) if runs[c]}


def settings_warnings(folders, configs):
    """Settings that differ between folders or configurations, or are missing."""
    seen, warnings = {}, []
    for path in (Path(f) / c / "settings.json" for f in folders for c in configs if (Path(f) / c).is_dir()):
        if not path.exists():
            warnings.append(f"{path} is missing, so its settings cannot be compared")
            continue
        for name, value in json.loads(path.read_text()).items():
            for key, v in value.items() if isinstance(value, dict) else [("", value)]:
                if key != "stall_prompt":  # differs on purpose
                    where = seen.setdefault(f"{name}.{key}".rstrip("."), {})
                    where.setdefault(json.dumps(v, sort_keys=True), []).append(str(path.parent))
    return warnings + [f"different {name}: " + "; ".join(f"{v} in {', '.join(at)}" for v, at in where.items())
                       for name, where in seen.items() if len(where) > 1]


def bootstrap(values, tasks):
    """95% interval of the mean. Episodes are redrawn within their task, as the tasks are fixed."""
    values, tasks, rng = np.asarray(values, float), np.asarray(tasks), np.random.default_rng(0)
    total = np.zeros(N_BOOT)
    for t in np.unique(tasks):
        v = values[tasks == t]
        total += v[rng.integers(len(v), size=(N_BOOT, len(v)))].sum(1)
    return [float(x) for x in np.percentile(total / len(values), [2.5, 97.5])]


def mcnemar(b, c):
    """Exact two-sided p-value. b and c: pairs that only the one or only the other side solved."""
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def compare(ours, other):
    """Paired comparison on the shared episodes, or None without any."""
    keys = sorted(ours.keys() & other.keys())
    if not keys:
        return None
    a, b = (np.array([bool(run[k]["success"]) for k in keys]) for run in (ours, other))
    diff = a.astype(int) - b
    gained, lost = int((diff > 0).sum()), int((diff < 0).sum())
    return dict(n=len(keys), ours=float(a.mean()), other=float(b.mean()), diff=float(diff.mean()),
                ci=bootstrap(diff, [k[1] for k in keys]), gained=gained, lost=lost, p=mcnemar(gained, lost))


def with_mode(ours, other, mode):
    """The episodes of `ours` where either side recovered from this failure mode."""
    return {k: m for k, m in ours.items() if any(
        r["mode"] == mode for side in (m, other.get(k, {})) for r in side.get("recoveries", []))}


def describe(run, base):
    """Everything about one configuration."""
    metas = list(run.values())
    won = [bool(m["success"]) for m in metas]
    recoveries = [m.get("recoveries", []) for m in metas]
    n_recoveries, vs = sum(map(len, recoveries)), compare(run, base)
    shared = sum(len(run[k].get("recoveries", [])) for k in run.keys() & base.keys())
    first, first_won = Counter(), Counter()
    for r, w in zip(recoveries, won):
        if r:
            first[r[0]["mode"], r[0]["primitive"]] += 1
            first_won[r[0]["mode"], r[0]["primitive"]] += w
    return dict(
        n=len(won), wins=sum(won), rate=float(np.mean(won)), ci=bootstrap(won, [k[1] for k in run]), vs_open_loop=vs,
        recoveries=n_recoveries, recoveries_per_episode=n_recoveries / len(won),
        gain_per_recovery=(vs["gained"] - vs["lost"]) / shared if vs and shared else None,
        first_recovery=[dict(mode=m, primitive=p, episodes=n, succeeded=first_won[m, p]) for (m, p), n in first.most_common()],
        seconds=float(np.mean([m["wall_s"] for m in metas])),
        tasks={t: [sum(w for w, k in zip(won, run) if k[1] == t), sum(k[1] == t for k in run)]
               for t in sorted({k[1] for k in run})})


def analyse(runs):
    base = runs.get(BASE, {})
    configs = {c: describe(run, base) for c, run in runs.items()}
    pairs = [dict(a=a, b=b, shows=text, **result) for a, b, text in PAIRS
             if a in runs and b in runs and (result := compare(runs[a], runs[b]))]
    # The two versions of `full` recover differently only from a missed grasp.
    missed = None
    if all(c in runs for c in PAIRS[0][:2]):
        ours, other = (runs[c] for c in PAIRS[0][:2])
        missed = compare(with_mode(ours, other, "grasp_miss"), other)
    ceiling = None
    if all(c in runs for c in (BASE, "full", "oracle")):
        keys = runs[BASE].keys() & runs["full"].keys() & runs["oracle"].keys()
        wins = {c: sum(bool(runs[c][k]["success"]) for k in keys) for c in (BASE, "full", "oracle")}
        if wins["oracle"] > wins[BASE]:
            ceiling = dict(n=len(keys), share=(wins["full"] - wins[BASE]) / (wins["oracle"] - wins[BASE]), wins=wins)
    warnings = []
    for c in runs:
        gpus = {m.get("gpu") for m in runs[c].values()}
        if gpus != (seen := {base[k].get("gpu") for k in runs[c] if k in base}) and seen:
            warnings.append(f"{c} ran on {gpus}, open_loop on {seen}: images, and so actions, can differ")
        if len(commits := {m.get("commit") for m in runs[c].values()}) > 1:
            warnings.append(f"{c} mixes code versions {sorted(map(str, commits))}")
        if missing := len(base.keys() - runs[c].keys()):
            warnings.append(f"{c} misses {missing} of the {len(base)} open-loop episodes")
    return dict(configs=configs, pairs=pairs, rq2_after_grasp_miss=missed, oracle_ceiling=ceiling, warnings=warnings)


def points(x):
    return f"{100 * x:+.1f}"


def p_value(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def interval(ci, show=points):
    return f"[{show(ci[0])}, {show(ci[1])}]"


def report(s):
    pct = "{:.1f}".format
    lines = ["Success rate in %, with 95% bootstrap intervals. 'Same, open loop' uses only the episodes of that row.", "",
             f"{'':40}{'won':>9}{'%':>7}{'95% CI':>15}{'same, open loop':>17}{'change':>8}{'95% CI':>16}{'gained/lost':>13}{'p':>8}"]
    for c, d in s["configs"].items():
        row = f"{NAMES.get(c, c):40}{d['wins']:>5}/{d['n']:<3}{pct(100 * d['rate']):>7}{interval([100 * x for x in d['ci']], pct):>15}"
        if c != BASE and (v := d["vs_open_loop"]):
            row += (f"{pct(100 * v['other']):>17}{points(v['diff']):>8}{interval(v['ci']):>16}"
                    f"{v['gained']:>8}/{v['lost']:<4}{p_value(v['p']).removeprefix('= '):>8}")
        lines.append(row)
    lines += ["", "Paired comparisons (change in points, exact McNemar test). Only the one marked RQ2 answers it; the others are exploratory.",
              "The p-value decides, the interval shows the size of the effect."] if s["pairs"] else []
    for r in s["pairs"]:
        lines.append(f"{NAMES[r['a']]} vs {NAMES[r['b']]}: {points(r['diff'])} {interval(r['ci'])}, "
                     f"gained {r['gained']}, lost {r['lost']}, p {p_value(r['p'])}, {r['n']} episodes. Shows: {r['shows']}")
        if (r["a"], r["b"]) == PAIRS[0][:2] and (m := s["rq2_after_grasp_miss"]):
            lines.append(f"    only episodes with a grasp_miss recovery in either: {points(m['diff'])} {interval(m['ci'])}, "
                         f"gained {m['gained']}, lost {m['lost']}, p {p_value(m['p'])}, {m['n']} episodes")
    if c := s["oracle_ceiling"]:
        lines += ["", f"Share of the oracle's gain that the full system gets: {100 * c['share']:.0f}% ({c['n']} episodes, wins {c['wins']})"]
    lines += ["", "Recoveries"]
    for c, d in s["configs"].items():
        if d["recoveries"]:
            gain = "" if d["gain_per_recovery"] is None else f", {d['gain_per_recovery']:+.2f} episodes won per recovery"
            lines.append(f"{NAMES.get(c, c)}: {d['recoveries_per_episode']:.2f} per episode{gain}, {d['seconds']:.0f} s per episode")
            lines += [f"    first {r['mode']} -> {r['primitive']}: {r['succeeded']}/{r['episodes']} episodes succeeded"
                      for r in d["first_recovery"]]
    return "\n".join(lines + (["", "CHECK", *s["warnings"]] if s["warnings"] else [])) + "\n"


# --- figures ---

INK, MUTED, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def figures(s, folder):
    os.environ["MPLBACKEND"] = "Agg"  # Colab exports an inline backend that other environments do not have
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": INK, "axes.edgecolor": AXIS})

    def canvas(rows, title, xlabel):
        fig, ax = plt.subplots(figsize=(11, 1.7 + 0.55 * rows), layout="constrained")
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel(xlabel)
        ax.set_ylim(rows - 0.4, -0.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        return fig, ax

    def mark(ax, y, x, ci, label):
        ax.plot([100 * v for v in ci], [y, y], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(100 * x, y, "o", ms=10, color=BLUE, mec="white", mew=2, zorder=3)
        ax.annotate(label, (1.01, y), xycoords=("axes fraction", "data"), va="center", fontsize=11, annotation_clip=False)

    configs = s["configs"]
    fig, ax = canvas(len(configs), "Task success", "Successful episodes (%), with 95% interval")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", color=GRID, lw=0.8)
    for y, (c, d) in enumerate(configs.items()):
        mark(ax, y, d["rate"], d["ci"], f"{100 * d['rate']:.0f}%  ({d['wins']}/{d['n']})")
        if c != BASE and d["vs_open_loop"]:
            ax.plot(100 * d["vs_open_loop"]["other"], y, "|", ms=17, mew=2.5, color=MUTED, zorder=4,
                    label="Open loop on the same episodes")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles[:1], labels[:1], loc="outside lower right", frameon=False)
    ax.set_yticks(range(len(configs)), [NAMES.get(c, c) for c in configs])
    fig.savefig(folder / "success.png", dpi=200)

    if pairs := s["pairs"]:
        fig, ax = canvas(len(pairs), "What each part adds", "Change in success (percentage points), with 95% interval")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.axvline(0, color=MUTED, lw=1.2)
        for y, r in enumerate(pairs):
            mark(ax, y, r["diff"], r["ci"], f"{points(r['diff'])}  (p {p_value(r['p'])}, n = {r['n']})")
        reach = max(6, *(100 * abs(v) for r in pairs for v in r["ci"])) * 1.1
        ax.set_xlim(-reach, reach)
        ax.set_yticks(range(len(pairs)), [f"{NAMES[r['a']]}\nvs {NAMES[r['b']]}" for r in pairs], fontsize=10)
        fig.savefig(folder / "pairs.png", dpi=200)

    tasks = sorted({t for d in configs.values() for t in d["tasks"]})
    fig, ax = canvas(len(configs), "Success by task (%)", "Task")
    rate = [[100 * d["tasks"][t][0] / d["tasks"][t][1] if t in d["tasks"] else np.nan for t in tasks] for d in configs.values()]
    ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
    ax.pcolormesh(np.arange(len(tasks) + 1) - 0.5, np.arange(len(configs) + 1) - 0.5, np.ma.masked_invalid(rate),
                  cmap=ramp, vmin=0, vmax=100, edgecolors="white", linewidth=2)
    for y, row in enumerate(rate):
        for x, v in enumerate(row):
            text = "–" if np.isnan(v) else f"{v:.0f}"
            ax.text(x, y, text, ha="center", va="center", fontsize=11, color="white" if v >= 60 else INK)
    ax.set_xticks(range(len(tasks)), tasks)
    ax.set_yticks(range(len(configs)), [NAMES.get(c, c) for c in configs])
    ax.set_ylim(len(configs) - 0.5, -0.5)
    ax.spines["bottom"].set_visible(False)
    fig.savefig(folder / "tasks.png", dpi=200)
    plt.close("all")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, nargs="+", required=True, help="folders that hold open_loop/, full/, ...")
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--seeds", type=parse_ranges, default="7")
    args = p.parse_args()
    if not (runs := load(args.out, args.seeds)):
        sys.exit(f"No finished episodes in {', '.join(map(str, args.out))}")
    s = analyse(runs)
    s["warnings"] += settings_warnings(args.out, runs)
    text = report(s)
    print(text)
    args.save.mkdir(parents=True, exist_ok=True)
    (args.save / "stats.txt").write_text(text, encoding="utf-8")
    (args.save / "stats.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    figures(s, args.save)
    print(f"saved in {args.save}")


if __name__ == "__main__":
    main()
