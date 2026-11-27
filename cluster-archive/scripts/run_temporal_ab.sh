#!/bin/bash
# Temporal fusion experiments, queued to start when the v1 smoke run finishes.
#
#   [1] level [C]: post-hoc map memory on the v1 checkpoint (0 params, no training)
#   [2] baseline decoder, 120 epochs (control)
#   [3] same decoder + temporal feature fusion (warped previous frame), 120 epochs
#
# [2] and [3] differ only by --temporal, on the same frames, seed and schedule,
# so any delta is attributable to the fusion.
set -u
cd $HOME/wato/repo/wato-bevfusion
export PATH=$HOME/wato/envs/bf/bin:$PATH
export PYTHONPATH=$PWD
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
export OMP_NUM_THREADS=4
unset CUDA_VISIBLE_DEVICES

CACHE=$HOME/wato/vector_cache
GT=$HOME/wato/vector_gt/vector_gt.jsonl
RES=$HOME/wato/vector_runs
mkdir -p "$RES"

echo "=== [0] warp sanity ==="
python tools/check_warp.py 2>&1 | tail -4

echo "=== [1] post-hoc map memory (level C, 0 params) ==="
if [ -f "$RES/v1/head_best.pth" ]; then
  python tools/temporal_memory.py --cache "$CACHE" --gt "$GT" \
    --ckpt "$RES/v1/head_best.pth" --sessions test5 --queries 200 2>&1 | tail -6
else
  echo "  (no v1 checkpoint yet, skipping)"
fi

echo "=== [2] baseline decoder ==="
python tools/train_vector.py --cache "$CACHE" --gt "$GT" --out "$RES/ab_base" \
  --epochs 120 --max-frames 128 --queries 128 --lr 5e-4 2>&1 \
  | grep -E "head params|^epoch +(1|20|40|60|80|100|120) |final|geometry-only|class histogram" | tail -14

echo "=== [3] temporal fusion ==="
python tools/train_vector.py --cache "$CACHE" --gt "$GT" --out "$RES/ab_temp" \
  --epochs 120 --max-frames 128 --queries 128 --lr 5e-4 --temporal 2>&1 \
  | grep -E "head params|^epoch +(1|20|40|60|80|100|120) |final|geometry-only|class histogram" | tail -14

echo "=== [4] memory on the temporal model ==="
if [ -f "$RES/ab_temp/head_best.pth" ]; then
  python tools/temporal_memory.py --cache "$CACHE" --gt "$GT" \
    --ckpt "$RES/ab_temp/head_best.pth" --sessions test5 --queries 128 2>&1 | tail -6
fi

echo "=== [5] capacity check: can the decoder fit 64 training frames? ==="
python tools/train_vector.py --cache "$CACHE" --gt "$GT" --out "$RES/fit_check" \
  --epochs 150 --max-frames 64 --queries 128 --lr 1e-3 --val-from-train 2>&1 \
  | grep -E "head params|^epoch +(1|25|50|75|100|125|150) |final|geometry-only|class histogram" | tail -14

echo "TEMPORAL_AB_DONE"
