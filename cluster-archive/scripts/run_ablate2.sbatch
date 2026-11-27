#!/bin/bash
#SBATCH --job-name=ablate2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000_blackwell_server_edition:1
#SBATCH --time=0-04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/users/gnakamot/wato/ablate2-%j.log
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PYTHONPATH=$PWD PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
python - <<'PY'
import yaml, pathlib
cfg = yaml.safe_load(open("configs/dualhead/finetune_eve_map_v2.yaml"))
root = "/users/gnakamot/wato/suite/gt"
for k in ("train","val","test"):
    cfg["data"][k]["root"] = root
    cfg["data"][k]["manifest"] = "manifest.json"
pathlib.Path("configs/dualhead/eval_suite.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print("wrote eval_suite.yaml")
PY
python eval_ablate.py --cfg configs/dualhead/eval_suite.yaml \
  --ckpt /users/gnakamot/wato/runs/a5_full_20261114_2243/epoch_22.pth \
  --sessions kingst,ring \
  --variants "${V:-base,no_lidar,range_30,no_intensity,dens_50,lidar_shuffle,yaw_p45,yaw_m45,yaw_p50,yaw_m50,yaw_180,z_m20,z_p20,flip_y}" \
  --out /users/gnakamot/wato/ablate_suite_${TAG:-a}.json 2>&1 | tail -32
