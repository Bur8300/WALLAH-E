import subprocess
subprocess.Popen("cd /content && MPLBACKEND=Agg MUJOCO_GL=egl nohup /content/venv_lr/bin/lerobot-eval --policy.path=HuggingFaceVLA/smolvla_libero --env.type=libero --env.task=libero_10 --eval.n_episodes=5 --eval.batch_size=5 --policy.device=cuda --output_dir=/content/out/smolvla > /content/smol.log 2>&1 &", shell=True)
print("smolvla started")
