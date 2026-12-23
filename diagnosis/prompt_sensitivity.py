"""Does OpenVLA still work when it is given only one sub-goal as its prompt?

From the start of an episode, runs the full instruction and each phrasing of each
sub-goal on the same initial states, and counts how often that sub-goal is reached.
Safe to rerun: it resumes. Prints the result table at the end.

    /content/venv/bin/python -m diagnosis.prompt_sensitivity --workers 4 \
        --out /content/drive/MyDrive/wallah-e-prompts
"""
import argparse
import json
import os
import sys
from pathlib import Path

from diagnosis.reprompt import SUB_GOALS
from recovery.controller import RecoveryConfig
from rollouts.episode import require_gpu_renderer, run_episode
from rollouts.launch import run_all
from rollouts.run_rollouts import SETTINGS, SUITE, git_commit, load_openvla
from rollouts.store import Episode, Store, parse_ranges, require_drive_mounted

SEED = 7
FULL = "full_prompt"
INSTRUCTIONS = list(SUB_GOALS)  # in LIBERO's task order
BDDL_ORDER = {3: (1, 0)}  # where LIBERO lists the goals in another order than SUB_GOALS


def phrasings(prompt):
    """The prompt that re-prompting uses, then the alternatives to compare it with."""
    head, sep, _ = prompt.partition(" and put it in the basket")
    if not sep:
        return [prompt]
    return [prompt, f"{head} and place it in the basket", f"{head.replace('pick up', 'put')} in the basket"]


def prompts(task):
    """config name -> (index of the sub-goal or None, prompt)"""
    found = {FULL: (None, INSTRUCTIONS[task])}
    for g, (_, prompt) in enumerate(SUB_GOALS[INSTRUCTIONS[task]]):
        for v, text in enumerate(phrasings(prompt)):
            found[f"goal{g}_v{v}"] = g, text
    return found


def planned(args):
    return [Episode(config, SEED, t, i) for t in args.tasks for config in prompts(t) for i in args.inits]


class GoalEnv:
    """Notes when each goal is first true. With a target, that goal alone ends the episode."""

    def __init__(self, env, order, target, wait_steps):
        self.env, self.target, self.wait_steps = env, target, wait_steps
        goals = env.env.parsed_problem["goal_state"]
        self.goals = [goals[i] for i in order]
        self.first = [None] * len(self.goals)
        self.steps = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.steps += 1
        for i, goal in enumerate(self.goals):
            if self.first[i] is None and self.env.env._eval_predicate(goal):
                self.first[i] = self.steps - self.wait_steps
        if self.target is not None:
            done = self.first[self.target] is not None
        return obs, reward, done, info


def report(store, tasks, inits):
    """Lines of a table: how often each sub-goal was reached, by prompt."""
    window = RecoveryConfig().prompt_steps
    lines = [f"reached / episodes (within the {window} steps that re-prompting gets)"]
    pooled = {}

    def cell(steps):
        return f"{sum(s is not None for s in steps)}/{len(steps)} ({sum(s is not None and s <= window for s in steps)})"

    for t in tasks:
        rows = {}
        for config in prompts(t):
            paths = [store.meta_path(Episode(config, SEED, t, i)) for i in inits]
            rows[config] = [json.loads(p.read_text()) for p in paths if p.exists()]
        for g in range(len(SUB_GOALS[INSTRUCTIONS[t]])):
            for config, (target, prompt) in prompts(t).items():
                if target not in (None, g):
                    continue
                steps = [r["goal_steps"][g] for r in rows[config]]
                pooled.setdefault("full" if target is None else config.split("_")[1], []).extend(steps)
                lines.append(f"task {t} goal {g}  {cell(steps):>12}  {prompt}")
    lines += [f"all tasks, {name}: {cell(steps)}" for name, steps in pooled.items()]
    return lines


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", type=parse_ranges, default="0,1,7")
    p.add_argument("--inits", type=parse_ranges, default="0-9")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=300, help="for the sub-goal prompts; the full one gets 520")
    p.add_argument("--log-dir", default="/content/prompt_logs")
    p.add_argument("--shard", help="set by the launcher")
    args = p.parse_args(argv)
    if any(not SUB_GOALS[INSTRUCTIONS[t]] for t in args.tasks):
        p.error("tasks 5 and 8 have no sub-goal prompts")
    return args


def work(args, store):
    """Run one shard."""
    index, count = map(int, args.shard.split("/"))
    todo = store.pending(planned(args)[index::count])
    print(f"shard {args.shard}: {len(todo)} episodes to run", flush=True)
    if not todo:
        return
    # From here on as in rollouts.run_rollouts.main.
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    sys.path[:0] = [os.environ.get("OPENVLA_DIR", "/content/openvla"), os.environ.get("LIBERO_DIR", "/content/LIBERO")]
    import torch
    from experiments.robot.libero.libero_utils import get_libero_env
    from experiments.robot.robot_utils import set_seed_everywhere
    from libero.libero import benchmark
    from OpenGL import GL

    openvla = load_openvla()
    suite = benchmark.get_benchmark_dict()[SUITE]()
    run_info = dict(commit=git_commit(), gpu=torch.cuda.get_device_name(0))
    env, env_task = None, None
    for ep in todo:
        if ep.task != env_task:
            if env is not None:
                env.close()
            env, instruction = get_libero_env(suite.get_task(ep.task), "openvla", resolution=256)
            env_task = ep.task
            if instruction != INSTRUCTIONS[ep.task]:
                raise RuntimeError(f"task {ep.task} is {instruction!r}, expected {INSTRUCTIONS[ep.task]!r}")
            env.sim._render_context_offscreen.gl_ctx.make_current()
            require_gpu_renderer(GL.glGetString(GL.GL_RENDERER).decode())
            init_states = suite.get_task_init_states(ep.task)
        target, prompt = prompts(ep.task)[ep.config]
        goal_env = GoalEnv(env, BDDL_ORDER.get(ep.task, (0, 1)), target, SETTINGS["wait_steps"])
        set_seed_everywhere(SEED)
        arrays, meta = run_episode(goal_env, init_states[ep.init], lambda obs: openvla(obs, prompt), SEED,
                                   SETTINGS["max_steps"] if target is None else args.max_steps,
                                   SETTINGS["wait_steps"])
        del arrays["features"]  # 30 MB per episode, and not needed here
        store.save(ep, arrays, {**meta, **run_info, "prompt": prompt, "goals": goal_env.goals,
                                "goal_steps": goal_env.first})
        print(ep, goal_env.first, flush=True)
    env.close()


def main():
    args = parse_args()
    require_drive_mounted(args.out)
    store = Store(args.out)
    table = {str(t): {c: text for c, (_, text) in prompts(t).items()} for t in range(len(INSTRUCTIONS))}
    store.check_settings(".", {**SETTINGS, "sub_goal_max_steps": args.max_steps, "prompts": table})
    if args.shard:
        return work(args, store)
    commands = [[sys.executable, "-m", "diagnosis.prompt_sensitivity", *sys.argv[1:], "--shard", f"{i}/{args.workers}"]
                for i in range(args.workers)]
    episodes = planned(args)
    failed = []
    if store.pending(episodes):
        failed = run_all(commands, args.log_dir, stagger=20, poll=60, on_poll=lambda: print(
            f"{len(episodes) - len(store.pending(episodes))}/{len(episodes)} episodes done", flush=True))
    text = "\n".join(report(store, args.tasks, args.inits))
    print(text)
    if failed or store.pending(episodes):
        sys.exit(f"Incomplete (failed workers: {failed}). Check {args.log_dir}, then rerun to resume.")
    (Path(args.out) / "report.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
