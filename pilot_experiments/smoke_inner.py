import os, time
os.environ["MPLBACKEND"]="Agg"  # Colab exports an inline backend the venv does not have
os.environ["MUJOCO_GL"]="egl"; os.environ["PYOPENGL_PLATFORM"]="egl"
import sys; sys.path.insert(0,"/content/openvla"); sys.path.insert(0,"/content/LIBERO")
import torch, transformers, numpy as np
print("torch", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), "tf", transformers.__version__)
x = torch.randn(1024,1024,device="cuda",dtype=torch.bfloat16); print("matmul ok", (x@x).float().mean().item())
from libero.libero import benchmark
from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action
suite = benchmark.get_benchmark_dict()["libero_10"]()
print("n_tasks", suite.n_tasks)
task = suite.get_task(0)
env, desc = get_libero_env(task, "openvla", resolution=256)
env.reset(); obs = env.set_init_state(suite.get_task_init_states(0)[0])
s=time.time()
for _ in range(50): obs,_,_,_ = env.step(get_libero_dummy_action("openvla"))
print("task0:", desc, "| sim+render Hz:", round(50/(time.time()-s),1), "| img", obs["agentview_image"].shape)
