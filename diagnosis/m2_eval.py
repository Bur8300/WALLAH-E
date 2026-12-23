"""M2 on the labelled windows: is its diagnosis right?

Needs the M2 server and the output of diagnosis.keyframes. Safe to rerun: it resumes. Each
prompt and version of the server gets its own folder, so they can be compared.

    /content/venv/bin/python -m diagnosis.m2_eval --out /content/drive/MyDrive/wallah-e --tasks 7-9
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from diagnosis import server
from diagnosis.client import MODES, NO_FAILURE, diagnosis_prompt, query_grid
from diagnosis.keyframes import label_rules, load_windows, outdated
from recovery.controller import PRIMITIVE
from rollouts.store import _write_atomic, parse_ranges, require_drive_mounted

SAVE_EVERY = 25
CLASSES = [NO_FAILURE, *MODES]
GROUP = {NO_FAILURE: NO_FAILURE, **{m: PRIMITIVE[m] for m in MODES}}


def roc_auc(positive, score):
    """Chance that a failure scores above a non-failure, ties counting half."""
    positive, score = np.asarray(positive, bool), np.asarray(score, float)
    a, b = score[positive][:, None], score[~positive][None]
    return float(((a > b) + 0.5 * (a == b)).mean()) if a.size and b.size else float("nan")


def confusion(truth, answer, names):
    """Counts, with the truth in rows and M2's answer in columns."""
    table = np.zeros((len(names), len(names)), int)
    for t, a in zip(truth, answer):
        table[names.index(t), names.index(a)] += 1
    return table


def f1(table):
    """Per class. nan for a class with neither windows nor answers."""
    total = table.sum(0) + table.sum(1)
    return np.divide(2 * np.diag(table), total, out=np.full(len(table), np.nan), where=total > 0)


def summarize(rows):
    """rows: dicts with mode, step, choice, p_failure and ms."""
    truth = [r["mode"] or NO_FAILURE for r in rows]
    answer = [r["choice"] or NO_FAILURE for r in rows]  # unreadable acts as no failure in the cascade
    six = confusion(truth, answer, CLASSES)
    groups = list(dict.fromkeys(GROUP.values()))
    three = confusion([GROUP[t] for t in truth], [GROUP[a] for a in answer], groups)
    failed = [t != NO_FAILURE for t in truth]
    binary = confusion(failed, [a != NO_FAILURE for a in answer], [False, True])
    n_failed = max(1, sum(failed))
    ms = [r["ms"] for r in rows]
    return dict(
        windows=len(rows), failures=sum(failed), unreadable=sum(r["choice"] is None for r in rows),
        roc_auc=roc_auc(failed, [r["p_failure"] for r in rows]),
        # Failures tend to come later than the other windows. M2 has to beat this to mean anything.
        roc_auc_from_step_alone=roc_auc(failed, [r["step"] for r in rows]), failure_f1=float(f1(binary)[1]),
        # Of the real failures, how many would get the right label, and the right recovery.
        mode_accuracy=float(np.diag(six)[1:].sum() / n_failed),
        recovery_accuracy=float(np.diag(three)[1:].sum() / n_failed),
        ms_median=float(np.median(ms)), ms_p95=float(np.percentile(ms, 95)),
        classes=CLASSES, f1=f1(six).tolist(), confusion=six.tolist(),
        groups=groups, group_f1=f1(three).tolist(), group_confusion=three.tolist())


def table(names, counts, scores):
    lines = [f"{'truth / answer':>16}" + "".join(f"{n[:11]:>12}" for n in names) + f"{'F1':>7}"]
    return lines + [f"{n:>16}" + "".join(f"{c:12d}" for c in row) + f"{s:7.2f}"
                    for n, row, s in zip(names, counts, scores)]


def report(s):
    lines = [f"{k}: {round(v, 3)}" for k, v in s.items() if isinstance(v, (int, float))]
    return "\n".join([*lines, "", *table(s["classes"], s["confusion"], s["f1"]), "",
                      *table(s["groups"], s["group_confusion"], s["group_f1"])])


def answer_all(windows, path, load_grid):
    """Ask M2 about every window that path has no answer for yet."""
    answers = json.loads(path.read_text()) if path.exists() else {}
    todo = [w for w in windows if w["id"] not in answers]

    def save():
        _write_atomic(path, lambda f: f.write(json.dumps(answers, indent=1).encode()))

    for i, w in enumerate(todo, 1):
        r = query_grid(load_grid(w["grid"]), w["n_frames"], w["instruction"])
        answers[w["id"]] = {k: r[k] for k in ("raw", "choice", "p_failure", "ms")}
        if i % SAVE_EVERY == 0 or i == len(todo):
            save()
            print(f"{i}/{len(todo)} windows", flush=True)
    return answers


def load_png(path):
    from PIL import Image
    with Image.open(path) as image:
        return np.array(image)


def version():
    """Changes with the prompt, and with the server's code: model, parser and token limit."""
    prompts = "".join(diagnosis_prompt(n, "") for n in range(1, 5))
    code = Path(server.__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(code + prompts.encode()).hexdigest()[:8]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", default="open_loop")
    p.add_argument("--tasks", type=parse_ranges, default="0-9")
    args = p.parse_args()
    require_drive_mounted(args.out)
    label_rules(args.out, args.config, args.tasks)
    if missing := outdated(args.out, args.config, args.tasks):
        sys.exit(f"{len(missing)} episodes have new labels; run diagnosis.keyframes first.")
    windows = load_windows(args.out, args.config, args.tasks)
    folder = args.out / "m2_eval" / f"{args.config}_{version()}"
    answers = answer_all(windows, folder / "answers.json", load_png)
    summary = summarize([{**w, **answers[w["id"]]} for w in windows])
    tasks = "-".join(map(str, args.tasks))
    text = f"tasks: {tasks}\n{report(summary)}"
    _write_atomic(folder / "prompt.txt", lambda f: f.write(f"{server.MODEL}\n\n{diagnosis_prompt(4, '<task>')}\n".encode()))
    _write_atomic(folder / f"summary_tasks{tasks}.json", lambda f: f.write(json.dumps(dict(tasks=args.tasks, **summary)).encode()))
    _write_atomic(folder / f"report_tasks{tasks}.txt", lambda f: f.write(text.encode()))
    print(f"{text}\n\nsaved in {folder}")


if __name__ == "__main__":
    main()
