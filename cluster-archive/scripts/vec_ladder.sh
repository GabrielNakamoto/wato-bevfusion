#!/bin/bash
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH PYTHONPATH=$PWD
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
unset CUDA_VISIBLE_DEVICES
C=/users/gnakamot/wato/vector_cache; G=/users/gnakamot/wato/vector_gt/vector_gt.jsonl
R=/users/gnakamot/wato/vector_runs; mkdir -p $R
run() {  # name, then args
  local name=$1; shift
  echo "=== $name $(date -u +%H:%M:%S)"
  python -u tools/train_vector.py --cache $C --gt $G --out $R/$name "$@" \
    > $R/$name.log 2>&1
  echo "  rc=$? $(grep -c '^epoch' $R/$name.log 2>/dev/null) epochs"
  grep -E "^epoch|geometry-only|class histogram|final:" $R/$name.log | tail -4
}
# 1. capacity: can it fit 64 training frames at all?
run fit_check --epochs 150 --max-frames 64 --queries 128 --lr 1e-3 --val-from-train
# 2. baseline on the full training split
run base200 --epochs 200 --queries 200 --lr 5e-4
# 3. baseline + stronger positive weighting (fight the background collapse)
run pos200 --epochs 200 --queries 200 --lr 5e-4 --pos-weight 3.0
# 4. temporal feature fusion, same budget as 2
run temp200 --epochs 200 --queries 200 --lr 5e-4 --temporal
echo "VEC_LADDER_DONE $(date -u +%H:%M:%S)"
