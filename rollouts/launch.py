"""Run rollouts with several workers on one GPU. Safe to rerun: it resumes.

    /content/venv/bin/python -m rollouts.launch --workers 4 \
        --tasks 0-3 --out /content/drive/MyDrive/wallah-e
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from rollouts.run_rollouts import parse_args, planned, run_name
from rollouts.store import Store, require_drive_mounted


def worker_commands(worker_args, workers):
    return [[sys.executable, "-m", "rollouts.run_rollouts", *worker_args, "--shard", f"{i}/{workers}"]
            for i in range(workers)]


def run_all(commands, log_dir, stagger, poll, on_poll=lambda: None):
    """Run commands in parallel, one log each. Returns the indices that failed."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MPLBACKEND": "Agg"}
    procs = []
    try:
        for i, cmd in enumerate(commands):
            if i:
                time.sleep(stagger)  # avoid loading every model at once
            with open(log_dir / f"worker{i}.log", "a") as log:
                procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
        while any(p.poll() is None for p in procs):
            on_poll()
            time.sleep(poll)
    finally:  # interrupting the launcher also stops its workers
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            p.wait()
    return [i for i, p in enumerate(procs) if p.returncode != 0]


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log-dir", default="/content/rollout_logs")
    own, worker_args = p.parse_known_args()
    args = parse_args(worker_args)
    require_drive_mounted(args.out)
    store, episodes = Store(args.out), planned(args)

    def progress():
        left = len(store.pending(episodes))
        print(f"{time.strftime('%H:%M:%S')} {len(episodes) - left}/{len(episodes)} episodes done", flush=True)

    failed = run_all(worker_commands(worker_args, own.workers), own.log_dir,
                     stagger=20, poll=60, on_poll=progress)
    progress()
    rows = store.results(run_name(args))
    for task in args.tasks:
        wins = [r["success"] for r in rows if r["task"] == task]
        print(f"task {task}: {sum(wins)}/{len(wins)} succeeded")
    if failed or store.pending(episodes):
        sys.exit(f"Incomplete (failed workers: {failed}). Check {own.log_dir}, then rerun to resume.")


if __name__ == "__main__":
    main()
