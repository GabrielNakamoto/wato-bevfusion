#!/bin/bash
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export PYTHONPATH=$PWD
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
unset CUDA_VISIBLE_DEVICES
CFG=configs/dualhead/finetune_eve_map_v3.yaml
CKPT=runs/run-7984145a-f31a63d7/epoch_40.pth
OUT=/users/gnakamot/wato/export
echo "--- fp32 logits (validated against torch) ---"
python -u export-segmap-finetuned.py --cfg $CFG --ckpt $CKPT \
  --out $OUT/head.seg.logits.fp32.onnx --input-shape 1,512,180,180 \
  --input-npy $OUT/head_input.npy --logits --validate 2>&1 | grep -E "wrote|flips|parity|OK|FAIL" | tail -4
echo "--- fp16 logits (deployed contract) ---"
python -u export-segmap-finetuned.py --cfg $CFG --ckpt $CKPT \
  --out $OUT/head.seg.logits.fp16.onnx --input-shape 1,512,180,180 --logits --half 2>&1 | grep -E "wrote|head:" | tail -3
