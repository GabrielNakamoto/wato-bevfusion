#!/bin/bash
#SBATCH --job-name=a5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=23:00:00
#SBATCH --requeue

# Resilient A5 staged dual-head run under SLURM.
#
# This is a copy of a5.sbatch with two additions:
#   1. --requeue so node failures / preemption restart the job.
#   2. the final full-val eval for epoch_<MAX_EPOCHS> runs *inside* the
#      allocation after training, so it no longer depends on a login-side
#      watcher surviving the job.
#
# a5.sbatch is left untouched because bash re-reads a running script from disk,
# so editing it while job 79 runs can corrupt that job.
#
#   sbatch --chdir=<repo> --output=<RUN>/slurm-%j.log \
#          --export=ALL,RUN=<RUN> scripts/csc3/a5_resilient.sbatch
set -uo pipefail

ROOT="${ROOT:-/users/gnakamot/wato}"
ENV="${ENV:-$ROOT/envs/bf}"
REPO="${REPO:-$ROOT/repo/wato-bevfusion}"
RUN="${RUN:-$ROOT/runs/a5_slurm_$(date +%Y%m%d_%H%M)}"
CONFIG="${CONFIG:-configs/dualhead/a5_staged.yaml}"
MAX_EPOCHS="${MAX_EPOCHS:-22}"
HOURS="${HOURS:-22}"

mkdir -p "$RUN"
cd "$REPO"

export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$PWD"
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

echo "[sbatch] job=${SLURM_JOB_ID:-local} node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} run=$RUN"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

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

  mpiexec --oversubscribe -np 2 \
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

# Final stage eval, inside this allocation so it survives login-side watchers.
final_ckpt="$RUN/epoch_${MAX_EPOCHS}.pth"
final_out="$RUN/eval_epoch_${MAX_EPOCHS}.json"
if [ -f "$final_ckpt" ] && [ ! -f "$final_out" ]; then
  echo "[sbatch] $(date '+%F %T') evaluating $final_ckpt"
  CUDA_VISIBLE_DEVICES="${EVAL_GPU:-1}" \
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
