"""Rollout worker: runs one shard of episodes, saving each as it finishes.

Normally started by rollouts.launch, which takes the same arguments.
"""
import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from diagnosis.labeler import Rules
from monitor.sensors import SensorRules
from rollouts.configs import CONFIGS, episode_arrays, episode_info, fingerprint, load_parts, make_policy, needs_probes
from rollouts.store import Store, parse_ranges, plan, require_drive_mounted, shard

SUITE = "libero_10"
SETTINGS = dict(suite=SUITE, checkpoint="openvla/openvla-7b-finetuned-libero-10",
                max_steps=520, wait_steps=10)
ACTION_TOKENS = 7


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=parse_ranges, required=True, help="e.g. 0-3 or 0,5")
    p.add_argument("--inits", type=parse_ranges, default="0-49", help="initial states (0-49)")
    p.add_argument("--seeds", type=parse_ranges, default="7,8")
    p.add_argument("--out", required=True, help="e.g. /content/drive/MyDrive/wallah-e")
    p.add_argument("--config", choices=list(CONFIGS), default="open_loop")
    p.add_argument("--probes", help="folder with the M1 probes and thresholds")
    p.add_argument("--every", type=int, default=100, help="steps between retries, for periodic")
    p.add_argument("--stand-ins", action="store_true",
                   help="fake any module that is missing; for testing only, saved to <config>_stand_in")
    p.add_argument("--stall-prompt", action="store_true",
                   help="full, full_m1, full_vlm and oracle: after rewinding from a stall, continue with the sub-goal prompt; "
                        "saved to <config>_stall_prompt")
    p.add_argument("--always-rewind", action="store_true",
                   help="full, full_m1 and oracle: rewind whatever the failure mode; saved to <config>_always_rewind")
    p.add_argument("--shard", default="0/1", help="set by rollouts.launch")
    args = p.parse_args(argv)
    if needs_probes(args.config) and not args.probes and not args.stand_ins:
        p.error(f"--config {args.config} needs --probes")
    if args.stall_prompt and args.config not in ("full", "full_m1", "full_vlm", "oracle"):
        p.error("--stall-prompt is only for the full configurations and oracle")
    if args.always_rewind and (args.config not in ("full", "full_m1", "oracle") or args.stall_prompt):
        p.error("--always-rewind is only for full, full_m1 and oracle, without --stall-prompt")
    return args


def run_name(args):
    return args.config + ("_stall_prompt" if args.stall_prompt else "") + (
        "_always_rewind" if args.always_rewind else "") + ("_stand_in" if args.stand_ins else "")


def run_settings(args, parts):
    """Everything that must stay the same across a configuration's episodes."""
    if args.config == "open_loop":
        return SETTINGS
    extra = dict(recovery=asdict(parts.recovery), stand_ins=parts.stand_ins)
    if args.config == "periodic":
        extra["every"] = args.every
    if args.config == "oracle":
        extra["rules"] = asdict(Rules())
    if args.config in ("full", "full_m1"):
        extra["sensors"] = asdict(SensorRules())
    if args.always_rewind:
        extra["always_rewind"] = True
    if needs_probes(args.config) and args.probes:
        extra["probes"] = fingerprint(args.probes)
    return {**SETTINGS, **extra}


def planned(args):
    return plan(run_name(args), args.seeds, args.tasks, args.inits)


def git_commit():
    r = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12"],
                       cwd=Path(__file__).parent, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def load_openvla():
    """Returns policy(obs, instruction) -> (action, features)."""
    import numpy as np
    from experiments.robot.libero.libero_utils import get_libero_image, quat2axisangle
    from experiments.robot.openvla_utils import get_processor
    from experiments.robot.robot_utils import (
        get_action, get_image_resize_size, get_model, invert_gripper_action,
        normalize_gripper_action)

    cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=SETTINGS["checkpoint"],
                          load_in_8bit=False, load_in_4bit=False, center_crop=True,
                          task_suite_name=SUITE, unnorm_key=SUITE)
    model, processor, resize = get_model(cfg), get_processor(cfg), get_image_resize_size(cfg)

    # Same features as SAFE's released rollouts: the last-layer state of the
    # newest token on each of the 7 action-token forward passes, (7, 4096).
    tokens = []
    model.language_model.model.norm.register_forward_hook(
        lambda _m, _i, out: tokens.append(out[0, -1].float().cpu().numpy().astype(np.float16)))

    def policy(obs, instruction):
        state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                                obs["robot0_gripper_qpos"]))
        tokens.clear()
        action = get_action(cfg, model, {"full_image": get_libero_image(obs, resize), "state": state},
                            instruction, processor=processor)
        if len(tokens) != ACTION_TOKENS:
            raise RuntimeError(f"expected {ACTION_TOKENS} forward passes, got {len(tokens)}")
        action = invert_gripper_action(normalize_gripper_action(action, binarize=True))
        return action, np.stack(tokens)
    return policy


def main():
    args = parse_args()
    require_drive_mounted(args.out)
    store = Store(args.out)
    parts = load_parts(args.config, args.probes, args.stand_ins, args.stall_prompt, args.always_rewind)
    store.check_settings(run_name(args), run_settings(args, parts))
    index, count = map(int, args.shard.split("/"))
    todo = store.pending(shard(planned(args), index, count))
    print(f"shard {args.shard}: {len(todo)} episodes to run", flush=True)
    if not todo:
        return

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    sys.path[:0] = [os.environ.get("OPENVLA_DIR", "/content/openvla"),
                    os.environ.get("LIBERO_DIR", "/content/LIBERO")]
    import torch
    from experiments.robot.libero.libero_utils import get_libero_env
    from experiments.robot.robot_utils import set_seed_everywhere
    from libero.libero import benchmark
    from OpenGL import GL
    from rollouts.episode import require_gpu_renderer, run_episode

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
            env.sim._render_context_offscreen.gl_ctx.make_current()
            run_info["renderer"] = GL.glGetString(GL.GL_RENDERER).decode()
            require_gpu_renderer(run_info["renderer"])
            init_states = suite.get_task_init_states(ep.task)
        policy = make_policy(parts, openvla, instruction, ep, args.every, env)
        set_seed_everywhere(ep.seed)
        arrays, meta = run_episode(env, init_states[ep.init], policy, ep.seed,
                                   SETTINGS["max_steps"], SETTINGS["wait_steps"])
        arrays.update(episode_arrays(policy))
        meta.update(episode_info(policy))
        store.save(ep, arrays, {**meta, **run_info, "instruction": instruction})
        print(json.dumps({**ep._asdict(), **meta}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
