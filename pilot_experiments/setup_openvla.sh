#!/bin/bash
# Consolidated from the pilot's setup.sh plus the fixes applied afterwards.
# This single-file version has NOT been run end to end.
set -x
unset UV_SYSTEM_PYTHON UV_PYTHON PIP_TARGET
cd /content
apt-get -qq install -y libegl1 libgl1 libosmesa6
pip -q install uv
uv python install 3.10
uv venv -p 3.10 /content/venv
PY=/content/venv/bin/python
uv pip install --python $PY torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
git clone -q https://github.com/Lifelong-Robot-Learning/LIBERO.git
git clone -q https://github.com/openvla/openvla.git
git clone -q https://github.com/vla-safe/SAFE.git safe
uv pip install --python $PY "transformers==4.40.1" "tokenizers==0.19.1" "timm==0.9.10" accelerate "numpy<2" sentencepiece draccus json-numpy jsonlines
uv pip install --python $PY robosuite==1.4.1 mujoco==3.1.6 bddl==1.0.1 easydict cloudpickle "gym==0.25.2" imageio imageio-ffmpeg opencv-python-headless hydra-core==1.2.0 einops wandb thop future matplotlib
(cd LIBERO && uv pip install --python $PY -e . --no-deps)
uv pip install --python $PY 'tensorflow-cpu==2.15.1' 'numpy<2' peft==0.11.1 rich huggingface_hub==0.23.4
printf 'torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\ntensorflow-cpu==2.15.1\ntensorflow==2.15.1\nnumpy<2\n' > ovr.txt
uv pip install --python $PY --override ovr.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -e /content/openvla
uv pip install --python $PY 'tensorflow-metadata==1.14.0' 'protobuf==3.20.3' scikit-learn
sed -i 's/torch.load(init_states_path)/torch.load(init_states_path, weights_only=False)/' LIBERO/libero/libero/benchmark/__init__.py
sed -i 's/attn_implementation="flash_attention_2"/attn_implementation="sdpa"/' openvla/experiments/robot/openvla_utils.py
# Colab ships NVIDIA's EGL library without the file that registers it, so MuJoCo
# silently renders on the CPU: about 7x slower, with different images.
if [ -e /usr/lib64-nvidia/libEGL_nvidia.so.0 ]; then
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
mkdir -p /root/.libero
cat > /root/.libero/config.yaml <<EOC
benchmark_root: /content/LIBERO/libero/libero
bddl_files: /content/LIBERO/libero/libero/bddl_files
init_states: /content/LIBERO/libero/libero/init_files
datasets: /content/LIBERO/libero/datasets
assets: /content/LIBERO/libero/libero/assets
EOC
echo SETUP_DONE
