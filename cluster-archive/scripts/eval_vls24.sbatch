#!/bin/bash
#SBATCH --job-name=eval_vls24
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000_blackwell_server_edition:1
#SBATCH --time=0-01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/users/gnakamot/wato/eval_vls24-%j.log
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PYTHONPATH=$PWD
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
export MPLBACKEND=Agg
python - <<'PY'
import yaml, pathlib
src = pathlib.Path("configs/dualhead/finetune_eve_map_v2.yaml")
cfg = yaml.safe_load(src.read_text())
root = "/users/gnakamot/wato/vls24/dataset_vls24_gt"
cfg["data"]["val"]["root"] = root
cfg["data"]["test"]["root"] = root
cfg["data"]["train"]["root"] = root
cfg["data"]["val"]["manifest"] = "manifest.json"
cfg["data"]["test"]["manifest"] = "manifest.json"
out = pathlib.Path("configs/dualhead/eval_vls24.yaml")
out.write_text(yaml.safe_dump(cfg, sort_keys=False))
print("wrote", out)
PY
echo "=== running ==="
python eval_eve_map.py --cfg configs/dualhead/eval_vls24.yaml \
  --ckpt /users/gnakamot/wato/runs/a5_full_20261114_2243/epoch_22.pth \
  --sessions vls24_kingst,vls24_ringday 2>&1 | tail -30
