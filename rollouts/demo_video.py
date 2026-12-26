"""Demo clips: the same start with different systems, side by side. Replays saved episodes, without OpenVLA.

    /content/venv/bin/python -m rollouts.demo_video --out <run folders> --save <folder>

Each clip is an .mp4 in real time (20 steps per second). The clips are selected examples, and say so.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

FPS = 20  # LIBERO runs 20 steps per second
SIZE, HEADER, FOOTER = 512, 64, 32  # pixels; all sides stay multiples of 16, as the codec needs
HOLD = 2 * FPS  # frames to stay on the result
NAMES = {"open_loop": "Open loop", "full_always_rewind": "Always rewind", "full": "Recovery by failure mode"}
GREY, ORANGE, GREEN, RED = (70, 70, 70), (215, 120, 0), (30, 130, 60), (175, 35, 35)


class Clip(NamedTuple):
    name: str
    title: str
    task: int
    init: int
    expected: dict  # config: should it succeed?


GRASP = "A missed grasp, fixed by going back above the object", dict(open_loop=False, full_always_rewind=False, full=True)
STALL = "A stall, fixed by a rewind", dict(open_loop=False, full=True)
FALSE = "A false alarm that ruins a good episode", dict(open_loop=True, full=False)
CLIPS = [Clip(name, title, task, init, expected) for name, (title, expected), task, init in [
    ("grasp", GRASP, 4, 43), ("stall", STALL, 6, 42), ("false_alarm", FALSE, 3, 48)]]
BACKUPS = [Clip(name, title, task, init, expected) for name, (title, expected), task, init in [
    ("grasp_backup", GRASP, 6, 46), ("stall_backup", STALL, 1, 38), ("false_alarm_backup", FALSE, 3, 18)]]


def find(folders, config, clip, seed=7):
    """The episode's .json in the first folder that has it."""
    relative = Path(config, f"seed{seed}", f"task{clip.task:02d}", f"init{clip.init:03d}.json")
    for folder in folders:
        path = Path(folder) / relative
        if path.exists() and path.with_suffix(".npz").exists():
            return path
    raise FileNotFoundError(f"{relative} is in none of {[str(f) for f in folders]}")


def status(meta, t):
    """(text, colour) for the header at step t. From meta["steps"] on, the episode is over."""
    if t >= meta["steps"]:
        return ("Success", GREEN) if meta["success"] else ("Failed", RED)
    done = 0
    for r in meta.get("recoveries", []):
        end = meta["steps"] if r["end"] is None else r["end"]
        if r["start"] <= t < end:
            return f"Alarm: {r['mode'].replace('_', ' ')} -> {r['primitive'].replace('_', '-')}", ORANGE
        done += t >= end
    return f"Running, {done} recover{'y' if done == 1 else 'ies'}" if done else "Running", GREY


def draw(images, metas, configs, title, t, fonts):
    """One video frame. images: one (SIZE, SIZE, 3) array per system."""
    from PIL import Image, ImageDraw
    frame = Image.new("RGB", (SIZE * len(images), HEADER + SIZE + FOOTER), "black")
    pen = ImageDraw.Draw(frame)
    for i, (image, meta, config) in enumerate(zip(images, metas, configs)):
        text, colour = status(meta, t)
        x = i * SIZE
        pen.rectangle([x, 0, x + SIZE - 1, HEADER - 1], fill=colour)
        pen.text((x + 10, 6), NAMES[config], fill="white", font=fonts[0])
        pen.text((x + 10, 36), f"{text}   (step {min(t, meta['steps'])})", fill="white", font=fonts[1])
        frame.paste(Image.fromarray(image), (x, HEADER))
        if colour != GREY:
            pen.rectangle([x, HEADER, x + SIZE - 1, HEADER + SIZE - 1], outline=colour, width=6)
        if i:
            pen.line([x, 0, x, HEADER + SIZE], fill="white", width=2)
    pen.text((10, HEADER + SIZE + 7), f"{title} (selected example)", fill="white", font=fonts[1])
    return np.asarray(frame)


def frames(replays, metas, configs, title, fonts):
    """All video frames. replays: one generator of images per system. A finished one keeps its last image."""
    images = [next(r) for r in replays]
    for t in range(max(m["steps"] for m in metas) + HOLD):
        if t:
            images = [next(r, last) for r, last in zip(replays, images)]
        yield draw(images, metas, configs, title, t, fonts)


def replay(env, path):
    """Workspace images of a saved episode, one per step, and one after the last action if it was saved."""
    from diagnosis.keyframes import rebuild
    with np.load(path.with_suffix(".npz")) as d:
        states, eef_pos = d["sim_states"], d["eef_pos"]
        final = d["final_sim_state"] if "final_sim_state" in d else None
    for t in range(len(states)):
        yield rebuild(env, states, eef_pos, t)["agentview_image"][::-1, ::-1].copy()  # LIBERO's images are upside down
    if final is not None:
        yield env.set_init_state(final)["agentview_image"][::-1, ::-1].copy()


def load_fonts():
    import matplotlib
    from PIL import ImageFont
    folder = Path(matplotlib.get_data_path(), "fonts", "ttf")
    return ImageFont.truetype(str(folder / "DejaVuSans-Bold.ttf"), 22), ImageFont.truetype(str(folder / "DejaVuSans.ttf"), 16)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", nargs="+", required=True, help="folders with the runs")
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--clips", nargs="+", choices=[c.name for c in CLIPS + BACKUPS], default=[c.name for c in CLIPS],
                   help="start one process per clip to render them at the same time")
    args = p.parse_args()
    # Before the slow part: every episode must exist and have the outcome its title claims.
    jobs = []
    for clip in (c for c in CLIPS + BACKUPS if c.name in args.clips):
        try:
            paths = [find(args.out, config, clip) for config in clip.expected]
        except FileNotFoundError as e:
            print(f"SKIPPED {clip.name}: {e}")
            continue
        metas = [json.loads(path.read_text()) for path in paths]
        for config, meta in zip(clip.expected, metas):
            events = [(r["mode"], r["primitive"], r["start"], r["end"]) for r in meta.get("recoveries", [])]
            print(f"{clip.name}: {config} {'success' if meta['success'] else 'failed'}, {meta['steps']} steps, {events}")
        if [m["success"] for m in metas] != list(clip.expected.values()):
            print(f"SKIPPED {clip.name}: the outcomes do not fit its title")
            continue
        jobs.append((clip, paths, metas))
    if not jobs:
        sys.exit("Nothing to render.")

    os.environ["MPLBACKEND"] = "Agg"  # Colab exports an inline backend the venv does not have
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    sys.path[:0] = [os.environ.get("OPENVLA_DIR", "/content/openvla"), os.environ.get("LIBERO_DIR", "/content/LIBERO")]
    import imageio
    from experiments.robot.libero.libero_utils import get_libero_env
    from libero.libero import benchmark

    suite, fonts = benchmark.get_benchmark_dict()["libero_10"](), load_fonts()
    args.save.mkdir(parents=True, exist_ok=True)
    for clip, paths, metas in jobs:
        envs = []
        for meta in metas:  # one simulator each, as they are replayed at the same time
            env, _ = get_libero_env(suite.get_task(clip.task), "openvla", resolution=SIZE)
            env.seed(meta["seed"])  # fixtures are placed at reset, not in the saved state
            env.reset()
            envs.append(env)
        target = args.save / f"{clip.name}_task{clip.task}_init{clip.init}.mp4"
        with imageio.get_writer(target, fps=FPS, codec="libx264", quality=8) as video:
            for i, frame in enumerate(frames([replay(e, q) for e, q in zip(envs, paths)], metas,
                                             list(clip.expected), clip.title, fonts)):
                video.append_data(frame)
                if i % 100 == 0:
                    print(f"{clip.name}: frame {i}", flush=True)
        for env in envs:
            env.close()
        print(f"saved {target}", flush=True)


if __name__ == "__main__":
    main()
