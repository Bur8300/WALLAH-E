set -x
unset UV_SYSTEM_PYTHON UV_PYTHON PIP_TARGET
cd /content
uv python install 3.12
uv venv -p 3.12 /content/venv_lr
uv pip install --python /content/venv_lr/bin/python "lerobot[smolvla,libero]"
/content/venv_lr/bin/python -c "import torch,lerobot;print('LR_OK',torch.__version__,lerobot.__version__ if hasattr(lerobot,'__version__') else '')"
/content/venv_lr/bin/lerobot-eval --help 2>&1 | head -5
echo LR_DONE
