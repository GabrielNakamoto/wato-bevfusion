#!/bin/bash
set -u
V=$HOME/wato/envs/gen
if [ ! -x "$V/bin/python" ]; then
  $HOME/wato/envs/bf/bin/python -m venv --system-site-packages "$V"
fi
PY=$V/bin/python
$PY -m pip install -q --upgrade pip 2>&1 | tail -1
$PY -m pip install -q diffusers==0.31.0 transformers accelerate safetensors pillow 2>&1 | tail -3
$PY -c "import diffusers, transformers, torch; print('diffusers', diffusers.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__)"
echo GEN_ENV_DONE
