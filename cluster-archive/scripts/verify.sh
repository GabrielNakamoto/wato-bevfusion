#!/bin/bash
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export PYTHONPATH=$PWD
unset CUDA_VISIBLE_DEVICES
python -u tools/verify_onnx_head.py \
  --cfg configs/dualhead/finetune_eve_map_v3.yaml \
  --ckpt runs/run-7984145a-f31a63d7/epoch_40.pth \
  --onnx /users/gnakamot/wato/export/head.seg.1x512x128x128.onnx \
         /users/gnakamot/wato/export/head.seg.1x512x180x180.onnx \
         /users/gnakamot/wato/export/head.seg.1x512x360x360.onnx \
  --input-npy /users/gnakamot/wato/export/head_input.npy > /users/gnakamot/wato/verify_onnx.log 2>&1
echo "rc=$?"
