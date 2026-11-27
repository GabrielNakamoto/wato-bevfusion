#!/bin/bash
#SBATCH --job-name=a5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue

# A5 staged run for the post-2026-11-15 csc3 policy: at most 1 GPU per job and
# a 12 h partition limit. Resumes from <RUN>/latest.pth and runs the final
# full-val eval inside the allocation.
#
# This is a single-process run (mpiexec -np 1), batch 8. The staged hook's
# cosine schedule is epoch-based, so halving the effective batch (2x8 -> 1x8)
# does not change the lr trajectory; only the gradient noise changes.
#
#   sbatch --chdir=<repo> --output=<RUN>/slurm-%j.log \
#          --export=ALL,RUN=<RUN> scripts/csc3/a5_resilient_1gpu.sbatch
set -uo pipefail

ROOT="${ROOT:-/users/gnakamot/wato}"
ENV="${ENV:-$ROOT/envs/bf}"
REPO="${REPO:-$ROOT/repo/wato-bevfusion}"
RUN="${RUN:-$ROOT/runs/a5_slurm_$(date +%Y%m%d_%H%M)}"
CONFIG="${CONFIG:-configs/dualhead/a5_staged.yaml}"
MAX_EPOCHS="${MAX_EPOCHS:-22}"
HOURS="${HOURS:-10}"

mkdir -p "$RUN"
cd "$REPO"

export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

echo "[sbatch] job=${SLURM_JOB_ID:-local} node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} run=$RUN"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# Self-chain: queue a successor that starts after this job ends in ANY state
# (including scancel / time limit). This replaces the flaky login-side
# resubmitter. The successor resumes from latest.pth; when it sees epoch_22 it
# exits without chaining again. One marker per job id avoids duplicates on
# SLURM requeue.
CHAIN="${CHAIN:-0}"
CHAIN_LIMIT="${CHAIN_LIMIT:-12}"
if [ -n "${SLURM_JOB_ID:-}" ] && [ ! -f "$RUN/epoch_${MAX_EPOCHS}.pth" ] \
   && [ "$CHAIN" -lt "$CHAIN_LIMIT" ] && [ ! -f "$RUN/.heir_${SLURM_JOB_ID}" ]; then
  if succ="$(sbatch --parsable --dependency=afterany:"${SLURM_JOB_ID}" \
    --chdir="$REPO" --output="$RUN/slurm-%j.log" \
    --export=RUN="$RUN",ROOT="$ROOT",CONFIG="$CONFIG",MAX_EPOCHS="$MAX_EPOCHS",HOURS="$HOURS",CHAIN=$((CHAIN + 1)) \
    "$REPO/scripts/csc3/a5_resilient_1gpu.sbatch" 2>&1)"; then
    touch "$RUN/.heir_${SLURM_JOB_ID}"
    echo "[sbatch] successor queued: $succ (chain=$((CHAIN + 1)))"
  else
    echo "[sbatch] WARNING: could not queue successor: $succ"
  fi
fi

deadline=$(( $(date +%s) + HOURS * 3600 ))

while [ ! -f "$RUN/epoch_${MAX_EPOCHS}.pth" ] && [ "$(date +%s)" -lt "$deadline" ]; do
  if [ -f "$RUN/latest.pth" ]; then
    config="$RUN/resume_config.yaml"
    "$ENV/bin/python" - "$CONFIG" "$RUN/latest.pth" "$config" <<'PY'
import sys
import yaml

base, ckpt, out = sys.argv[1:4]
cfg = yaml.safe_load(open(base))
cfg["resume_from"] = ckpt
cfg["load_from"] = None
yaml.safe_dump(cfg, open(out, "w"), sort_keys=True, default_flow_style=False)
print(f"[sbatch] resuming from {ckpt}")
PY
  else
    config="$CONFIG"
    echo "[sbatch] fresh start"
  fi

  export MASTER_HOST="localhost:$("$ENV/bin/python" -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1]);s.close()')"
  echo "[sbatch] $(date '+%F %T') launching (config=$config master=$MASTER_HOST)"

  mpiexec --oversubscribe -np 1 \
    -x MASTER_HOST -x PYTHONPATH -x CUDA_VISIBLE_DEVICES -x NCCL_DEBUG \
    -x CUDA_MPS_PIPE_DIRECTORY -x CUDA_MPS_LOG_DIRECTORY \
    -x OMPI_MCA_btl_vader_single_copy_mechanism \
    "$ENV/bin/python" tools/train.py "$config" --run-dir "$RUN" --no-validate
  rc=$?
  echo "[sbatch] $(date '+%F %T') training exited rc=$rc"
  if [ $rc -eq 0 ]; then
    break
  fi
  sleep 30
done

final_ckpt="$RUN/epoch_${MAX_EPOCHS}.pth"
final_out="$RUN/eval_epoch_${MAX_EPOCHS}.json"
if [ -f "$final_ckpt" ] && [ ! -f "$final_out" ]; then
  echo "[sbatch] $(date '+%F %T') evaluating $final_ckpt"
  CUDA_VISIBLE_DEVICES=0 \
  CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps \
  CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log \
  "$ENV/bin/python" tools/eval_map.py "$CONFIG" \
    --checkpoint "$final_ckpt" --split val --out "$final_out" \
    > "$RUN/eval_epoch_${MAX_EPOCHS}.log" 2>&1
  echo "[sbatch] $(date '+%F %T') final eval rc=$?"
  echo "[sbatch] $(tr -d '\r' < "$RUN/eval_epoch_${MAX_EPOCHS}.log" | tail -4)"
fi

echo "[sbatch] $(date '+%F %T') done; checkpoints:"
ls -1 "$RUN"/epoch_*.pth 2>/dev/null | tail -3
