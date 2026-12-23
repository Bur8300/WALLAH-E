"""The images M2 would have seen at each labelled failure, plus windows without one.

Run diagnosis.label first. Needs the GPU for rendering. Safe to rerun: it resumes.

    /content/venv/bin/python -m diagnosis.keyframes --out /content/drive/MyDrive/wallah-e --tasks 7-9

Writes <out>/keyframes/<config>/seed7/task07/init012.json and one grid per window, and
<out>/review_<rules>/ with sheets for checking labels by eye.
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from diagnosis.client import FRAME_GAP, make_grid
from diagnosis.label import MAX_ERROR
from rollouts.store import _write_atomic, parse_ranges, require_drive_mounted

N_FRAMES = 4  # as in recovery.cascade.Cascade
SPAN = (N_FRAMES - 1) * FRAME_GAP  # steps between the first and the last frame
NEGATIVES = 4  # per successful episode
SHEET_ROWS = 3


def frame_steps(step):
    """The steps M2 sees at `step`, oldest first. Fewer early in an episode."""
    return [t for t in range(step - SPAN, step + 1, FRAME_GAP) if t >= 0]


def pick_windows(label):
    """[(step, mode or None), ...] for one episode.

    Failures: the first of each mode, at the step where the rule could tell. One that
    follows another failure within the time M2 sees is left out, as its images show both.
    No failure: from successful episodes only, spread over the time before anything went wrong.
    They end SPAN steps before the first onset, because a mistake can show before a rule
    dates it: a wrong object is already held before it counts as lifted.
    """
    found, seen, previous = [], set(), None
    for f in label["failures"]:
        clear = previous is None or f["step"] - previous > SPAN
        if clear and f["mode"] not in seen:
            found.append((f["step"], f["mode"]))
            seen.add(f["mode"])
        previous = f["step"]
    if label["success"]:
        end = label["failures"][0]["onset"] - SPAN if label["failures"] else label["steps"]
        found += [(t, None) for t in sorted({int(end * (i + 0.5) / NEGATIVES) for i in range(NEGATIVES)}) if t < end]
    return found


def rebuild(env, states, eef_pos, step):
    """The observation the policy got at `step`."""
    obs = env.set_init_state(states[step])
    error = np.abs(obs["robot0_eef_pos"] - eef_pos[step]).max()
    if error > MAX_ERROR:
        raise RuntimeError(f"step {step}: the rebuilt arm is {100 * error:.1f} cm off, so the images would be wrong")
    return obs


def outdated(out, config, tasks):
    """[(task, label path, label, keyframes path), ...] where the windows are missing or do not fit the label."""
    found = []
    for task in tasks:
        for path in sorted((Path(out) / "labels" / config).glob(f"seed*/task{task:02d}/init*.json")):
            label = json.loads(path.read_text())
            target = Path(out) / "keyframes" / path.relative_to(Path(out) / "labels")
            saved = json.loads(target.read_text()) if target.exists() else None
            if (saved is None or saved["rules"] != label["rules"]
                    or [(w["step"], w["mode"]) for w in saved["windows"]] != pick_windows(label)):
                found.append((task, path, label, target))
    return found


def label_rules(out, config, tasks):
    """The one version of the rules behind these labels. Exits if there is none, or more."""
    rules = {json.loads(p.read_text())["rules"]["code"] for t in tasks
             for p in (Path(out) / "labels" / config).glob(f"seed*/task{t:02d}/init*.json")}
    if len(rules) != 1:
        sys.exit("No labels found; run diagnosis.label first." if not rules else
                 "The labels come from different rules; rerun diagnosis.label for all of these tasks.")
    return rules.pop()


def load_windows(out, config, tasks):
    """All extracted windows: dicts with id, grid (path), mode, step, n_frames, instruction."""
    rows = []
    for task in tasks:
        for path in sorted((Path(out) / "keyframes" / config).glob(f"seed*/task{task:02d}/init*.json")):
            rows += [{**w, "grid": path.parent / w["file"]} for w in json.loads(path.read_text())["windows"]]
    return rows


def pick_for_review(windows, count):
    """Up to `count` failures, taking turns between the modes so that rare ones are included."""
    by_mode = {}
    for w in random.Random(0).sample(windows, len(windows)):
        if w["mode"]:
            by_mode.setdefault(w["mode"], []).append(w)
    picked = []
    while len(picked) < count and any(by_mode.values()):
        for mode in sorted(by_mode):
            if by_mode[mode] and len(picked) < count:
                picked.append(by_mode[mode].pop())
    return picked


def write_review(folder, picked):
    """Numbered sheets, and a table to fill in."""
    from PIL import Image, ImageDraw
    folder.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(picked), SHEET_ROWS):
        rows = picked[start:start + SHEET_ROWS]
        sheet = Image.new("RGB", (1024, 544 * len(rows)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, w in enumerate(rows):
            draw.text((4, 544 * i + 2), f"#{start + i + 1}  {w['mode']}  ({w['obj']})   {w['id']}\n{w['instruction']}",
                      fill="black")
            with Image.open(w["grid"]) as grid:
                sheet.paste(grid, (0, 544 * i + 32))
        sheet.save(folder / f"sheet{start // SHEET_ROWS + 1:02d}.png")
    # Last: if this exists, the sheets are complete, and it may hold someone's answers.
    with open(folder / "review.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["number", "id", "label", "correct (y/n)", "comment"])
        table.writerows([i + 1, w["id"], w["mode"], "", ""] for i, w in enumerate(picked))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", default="open_loop")
    p.add_argument("--tasks", type=parse_ranges, default="0-9")
    p.add_argument("--review", type=int, default=30, help="labels to put on the review sheets")
    args = p.parse_args()
    require_drive_mounted(args.out)

    rules, todo = label_rules(args.out, args.config, args.tasks), {}
    for task, *episode in outdated(args.out, args.config, args.tasks):
        todo.setdefault(task, []).append(episode)
    if todo:
        extract(args, todo)
    windows = load_windows(args.out, args.config, args.tasks)
    print("windows:", dict(Counter(w["mode"] or "none" for w in windows)))
    folder = args.out / f"review_{rules}_tasks{'-'.join(map(str, args.tasks))}"
    if (folder / "review.csv").exists():
        print(f"{folder} exists and was left as it is")
    else:
        write_review(folder, pick_for_review(windows, args.review))
        print(f"check the labels in {folder}")


def extract(args, todo):
    os.environ["MPLBACKEND"] = "Agg"  # Colab exports an inline backend the venv does not have
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    sys.path[:0] = [os.environ.get("OPENVLA_DIR", "/content/openvla"), os.environ.get("LIBERO_DIR", "/content/LIBERO")]
    from experiments.robot.libero.libero_utils import get_libero_env
    from libero.libero import benchmark
    from OpenGL import GL
    from PIL import Image

    from rollouts.episode import require_gpu_renderer

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    for task, episodes in todo.items():
        env, instruction = get_libero_env(suite.get_task(task), "openvla", resolution=256)
        env.sim._render_context_offscreen.gl_ctx.make_current()
        require_gpu_renderer(GL.glGetString(GL.GL_RENDERER).decode())
        env_seed = None
        for path, label, target in episodes:
            source = args.out / path.relative_to(args.out / "labels")
            seed = json.loads(source.read_text())["seed"]
            if env_seed != seed:  # fixtures are placed at reset, not in the saved state
                env.seed(seed)
                env.reset()
                env_seed = seed
            with np.load(source.with_suffix(".npz")) as data:
                states, eef_pos = data["sim_states"], data["eef_pos"]
            target.parent.mkdir(parents=True, exist_ok=True)
            objects = {f["step"]: f["obj"] for f in label["failures"]}
            windows = []
            for step, mode in pick_windows(label):
                steps = frame_steps(step)
                name = f"{target.stem}_t{step:03d}"
                Image.fromarray(make_grid([rebuild(env, states, eef_pos, t) for t in steps])).save(
                    target.parent / f"{name}.png")
                windows.append(dict(id=(target.parent.relative_to(args.out / "keyframes") / name).as_posix(),
                                    file=f"{name}.png", mode=mode, obj=objects.get(step) if mode else None,
                                    step=step, n_frames=len(steps), success=label["success"], instruction=instruction))
            text = json.dumps(dict(rules=label["rules"], windows=windows), indent=1)
            _write_atomic(target, lambda f: f.write(text.encode()))
            print(target.parent.name, target.stem, [w["mode"] for w in windows], flush=True)
        env.close()


if __name__ == "__main__":
    main()
