"""Label logged episodes with the failures the rules find. Safe to rerun: it resumes.

    /content/venv/bin/python -m diagnosis.label --out /content/drive/MyDrive/wallah-e --tasks 0-3

Writes <out>/labels/<config>/seed7/task03/init012.json. Needs no GPU.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from diagnosis import labeler
from diagnosis.labeler import FailureDetector, Rules, read_facts
from rollouts.store import parse_ranges


MAX_ERROR = 0.005  # metres between the logged and the rebuilt arm


def label(env, states, actions, eef_pos):
    """All failures in one episode, in order. The first is usually the cause."""
    detector, failures = FailureDetector(), []
    for t, state in enumerate(states):
        env.set_state(state)
        env.sim.forward()
        facts = read_facts(env, actions[t - 1][6] if t else -1)
        error = np.abs(facts.eef - eef_pos[t]).max()
        if error > MAX_ERROR:
            raise RuntimeError(f"step {t}: the rebuilt arm is {100 * error:.1f} cm off, so labels would be wrong")
        failure = detector.update(facts)
        if failure:
            failures.append(asdict(failure))
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", default="open_loop")
    p.add_argument("--tasks", type=parse_ranges, default="0-9")
    args = p.parse_args()

    os.environ["MPLBACKEND"] = "Agg"  # Colab exports an inline backend the venv does not have
    sys.path.insert(0, os.environ.get("LIBERO_DIR", "/content/LIBERO"))
    from libero.libero import get_libero_path
    from libero.libero.benchmark.libero_suite_task_map import libero_task_map
    from libero.libero.envs.env_wrapper import ControlEnv

    # Labels from older rules are redone, whether a threshold or the code changed.
    code = hashlib.sha256(Path(labeler.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
    rules, first = dict(asdict(Rules()), code=code), Counter()
    for task in args.tasks:
        bddl = Path(get_libero_path("bddl_files"), "libero_10", libero_task_map["libero_10"][task] + ".bddl")
        env, env_seed = None, None
        for path in sorted((args.out / args.config).glob(f"seed*/task{task:02d}/init*.json")):
            target = args.out / "labels" / path.relative_to(args.out)
            meta = json.loads(path.read_text())
            if target.exists() and json.loads(target.read_text())["rules"] == rules:
                failures = json.loads(target.read_text())["failures"]
            else:
                if env is None:
                    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_offscreen_renderer=False)
                if env_seed != meta["seed"]:  # fixtures are placed at reset, not in the saved state
                    env.seed(meta["seed"])
                    env.reset()
                    env_seed = meta["seed"]
                with np.load(path.with_suffix(".npz")) as data:
                    failures = label(env, data["sim_states"], data["actions"], data["eef_pos"])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(dict(success=meta["success"], steps=meta["steps"],
                                                  rules=rules, failures=failures), indent=1))
            modes = [f"{f['mode']}@{f['onset']}" for f in failures]
            print(f"task {task} init {meta['init']} seed {meta['seed']}",
                  "success" if meta["success"] else "FAILED ", *modes, flush=True)
            first[meta["success"], failures[0]["mode"] if failures else "none"] += 1
        if env is not None:
            env.close()
    for (success, mode), n in sorted(first.items()):
        print(f"{'success' if success else 'failed'} episodes, first failure {mode}: {n}")


if __name__ == "__main__":
    main()
