"""P1 pilot: OpenVLA on LIBERO-10. Measures control Hz, success, and logs
SAFE-style last-layer hidden states (prompt-end token, before action decoding).
Usage: python pilot_openvla.py --tasks 0,1 --trials 3 --out /content/out/w0
"""
import argparse, json, os, sys, time
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, "/content/openvla")
sys.path.insert(0, "/content/LIBERO")
import numpy as np, torch
from dataclasses import dataclass
from libero.libero import benchmark
from experiments.robot.libero.libero_utils import (
    get_libero_env, get_libero_dummy_action, get_libero_image, quat2axisangle)
from experiments.robot.robot_utils import (
    get_model, get_action, get_image_resize_size, normalize_gripper_action,
    invert_gripper_action, set_seed_everywhere)
from experiments.robot.openvla_utils import get_processor

p = argparse.ArgumentParser()
p.add_argument("--tasks", default="0")
p.add_argument("--trials", type=int, default=3)
p.add_argument("--out", default="/content/out/w0")
p.add_argument("--seed", type=int, default=7)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)


@dataclass
class Cfg:
    model_family: str = "openvla"
    pretrained_checkpoint: str = "openvla/openvla-7b-finetuned-libero-10"
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    center_crop: bool = True
    task_suite_name: str = "libero_10"
    unnorm_key: str = "libero_10"


cfg = Cfg()
set_seed_everywhere(a.seed)
t0 = time.time()
model = get_model(cfg)
processor = get_processor(cfg)
print(f"model load {time.time()-t0:.1f}s", flush=True)

# SAFE-style feature: final LLM hidden state of the last prompt token, captured
# on the first forward pass of each predict_action call.
feat_buf = {"armed": False, "vec": None}
def hook(_m, _i, out):
    if feat_buf["armed"]:
        h = out[0] if isinstance(out, tuple) else out
        feat_buf["vec"] = h[0, -1].float().cpu().numpy().astype(np.float16)
        feat_buf["armed"] = False
model.language_model.model.norm.register_forward_hook(hook)

resize = get_image_resize_size(cfg)
suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
MAX_STEPS, WAIT = 520, 10
summary = []
for tid in [int(x) for x in a.tasks.split(",")]:
    task = suite.get_task(tid)
    init_states = suite.get_task_init_states(tid)
    env, desc = get_libero_env(task, cfg.model_family, resolution=256)
    for ep in range(a.trials):
        env.reset()
        obs = env.set_init_state(init_states[ep])
        feats, inf_times, done, t = [], [], False, 0
        ep_t0 = time.time()
        while t < MAX_STEPS + WAIT:
            if t < WAIT:
                obs, _, done, _ = env.step(get_libero_dummy_action(cfg.model_family))
                t += 1
                continue
            img = get_libero_image(obs, resize)
            ob = {"full_image": img, "state": np.concatenate((
                obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"]))}
            torch.cuda.synchronize(); s = time.time()
            feat_buf["armed"] = True
            act = get_action(cfg, model, ob, desc, processor=processor)
            torch.cuda.synchronize(); inf_times.append(time.time() - s)
            feats.append(feat_buf["vec"])
            act = invert_gripper_action(normalize_gripper_action(act, binarize=True))
            obs, _, done, _ = env.step(act.tolist())
            t += 1
            if done:
                break
        wall = time.time() - ep_t0
        np.save(f"{a.out}/feat_t{tid}_e{ep}.npy", np.stack(feats))
        r = dict(task=tid, ep=ep, success=bool(done), steps=t - WAIT,
                 wall_s=round(wall, 1), inf_ms=round(1000 * float(np.mean(inf_times)), 1),
                 ctrl_hz=round((t - WAIT) / wall, 2))
        summary.append(r)
        print(json.dumps(r), flush=True)
    env.close()
json.dump(summary, open(f"{a.out}/summary.json", "w"))
print("WORKER_DONE", flush=True)
