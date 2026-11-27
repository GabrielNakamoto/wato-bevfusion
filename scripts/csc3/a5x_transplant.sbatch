#!/bin/bash
#SBATCH --job-name=a5x
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00

# Map-head transplant experiment.
#   1. evaluate the spliced checkpoint (official seg classifier -> epoch_22)
#   2. if the init is not catastrophically bad, fine-tune heads.map for 2 epochs
#   3. evaluate epoch_2
#
#   sbatch --chdir=<repo> --output=<RUN>/slurm-%j.log \
#          --export=ALL,RUN=<RUN>,ROOT=/users/gnakamot/wato scripts/csc3/a5x_transplant.sbatch
set -uo pipefail

ROOT="${ROOT:-/users/gnakamot/wato}"
ENV="${ENV:-$ROOT/envs/bf}"
REPO="${REPO:-$ROOT/repo/wato-bevfusion}"
RUN="${RUN:-$ROOT/runs/a5x_transplant_$(date +%Y%m%d_%H%M)}"
INIT="${INIT:-$RUN/transplant_init.pth}"
CONFIG="${CONFIG:-configs/dualhead/a5x_transplant.yaml}"
BASE_CONFIG="${BASE_CONFIG:-configs/dualhead/a5_staged.yaml}"
MIN_INIT_MIOU="${MIN_INIT_MIOU:-0.28}"

cd "$REPO"
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=0
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
mkdir -p "$RUN"

echo "[a5x] job=${SLURM_JOB_ID:-local} node=$(hostname) run=$RUN init=$INIT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

eval_ckpt() {
  local ckpt="$1" out="$2" log="$3"
  echo "[a5x] $(date '+%F %T') eval $ckpt"
  "$ENV/bin/python" tools/eval_map.py "$BASE_CONFIG" --checkpoint "$ckpt" --split val --out "$out" > "$log" 2>&1
  echo "[a5x] $(date '+%F %T') eval rc=$? ($out)"
}

[ -f "$INIT" ] || { echo "[a5x] missing $INIT"; exit 1; }

eval_ckpt "$INIT" "$RUN/eval_transplant_init.json" "$RUN/eval_transplant_init.log"

if [ -f "$RUN/eval_transplant_init.json" ]; then
  miou="$("$ENV/bin/python" -c "import json;print(json.load(open('$RUN/eval_transplant_init.json'))['map']['miou_max'])")"
  echo "[a5x] transplant init mIoU@max=$miou (min=$MIN_INIT_MIOU)"
  if "$ENV/bin/python" -c "import sys;sys.exit(0 if float('$miou') < float('$MIN_INIT_MIOU') else 1)"; then
    echo "[a5x] init below threshold; skipping fine-tune (set MIN_INIT_MIOU=0 to force)"
    exit 0
  fi
fi

echo "[a5x] $(date '+%F %T') training 2 epochs from transplant init"
export MASTER_HOST="localhost:$("$ENV/bin/python" -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1]);s.close()')"
mpiexec --oversubscribe -np 1 \
  -x MASTER_HOST -x PYTHONPATH -x CUDA_VISIBLE_DEVICES -x NCCL_DEBUG \
  -x CUDA_MPS_PIPE_DIRECTORY -x CUDA_MPS_LOG_DIRECTORY \
  -x OMPI_MCA_btl_vader_single_copy_mechanism \
  "$ENV/bin/python" tools/train.py "$CONFIG" --run-dir "$RUN" --no-validate \
  > "$RUN/train.log" 2>&1
echo "[a5x] $(date '+%F %T') train rc=$?"

if [ -f "$RUN/epoch_2.pth" ]; then
  eval_ckpt "$RUN/epoch_2.pth" "$RUN/eval_transplant_ep2.json" "$RUN/eval_transplant_ep2.log"
fi
echo "[a5x] $(date '+%F %T') done"
