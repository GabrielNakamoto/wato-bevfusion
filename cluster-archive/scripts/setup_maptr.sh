#!/bin/bash
# Separate conda env for MapTRv2 (mmdet3d 1.x + mmcv 2.x, a different stack from
# our 0.17 fork). Blackwell needs torch >= 2.7/cu128, so mmcv must be built from
# source against the same torch -- that is the risky part, hence its own log.
set -u
cd $HOME/wato/repo
[ -d MapTR ] || git clone --depth 1 https://github.com/hustvl/MapTR.git 2>&1 | tail -2
cd MapTR
PY=$HOME/wato/envs/maptr/bin/python
if [ ! -x "$PY" ]; then
  "$HOME/miniforge3/bin/conda" create -y -p "$HOME/wato/envs/maptr" python=3.10 2>&1 | tail -3
fi
$PY -m pip install -q --upgrade pip setuptools wheel 2>&1 | tail -1
$PY -m pip install -q torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
$PY -m pip install -q "numpy<2" opencv-python-headless pyyaml scipy shapely matplotlib tqdm ninja 2>&1 | tail -2
echo "=== building mmcv 2.1.0 against torch 2.9 (this is the risky step) ==="
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export TORCH_CUDA_ARCH_LIST=12.0
MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=32 $PY -m pip install mmcv==2.1.0 2>&1 | tail -25
$PY -c "import torch, mmcv; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('mmcv', mmcv.__version__)" 2>&1 | tail -3
echo "=== mmdet3d 1.4 (no ops build needed) ==="
$PY -m pip install -q mmdet==3.3.0 2>&1 | tail -2
cd $HOME/wato/repo && [ -d mmdetection3d ] || git clone --depth 1 -b v1.4.0 https://github.com/open-mmlab/mmdetection3d.git 2>&1 | tail -2
cd $HOME/wato/repo/mmdetection3d && $PY -m pip install -q -v -e . 2>&1 | tail -5
echo "SETUP_DONE"
