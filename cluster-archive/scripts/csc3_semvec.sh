#!/bin/bash
set -u
cd $HOME/wato
export PATH=/users/gnakamot/miniforge3/bin:$PATH
[ -d $HOME/wato/envs/semvec ] || conda create -q -y -p $HOME/wato/envs/semvec python=3.9
PY=$HOME/wato/envs/semvec/bin/python
$PY -m pip install -q --upgrade pip wheel
$PY -m pip install -q torch==1.10.0+cu113 torchvision==0.11.1+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
$PY -m pip install -q "numpy==1.23.5"
$PY -m pip install -q mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
$PY -m pip install -q mmdet==2.14.0 mmsegmentation==0.14.1 timm scikit-image numba \
  plyfile nuscenes-devkit networkx yacs lyft_dataset_sdk trimesh ipython pyquaternion \
  shapely terminaltables matplotlib
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
echo "CSC3_SEMVEC_DONE"
