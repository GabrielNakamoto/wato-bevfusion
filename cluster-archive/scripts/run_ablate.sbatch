#!/bin/bash
#SBATCH --job-name=ablate
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000_blackwell_server_edition:1
#SBATCH --time=0-03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/users/gnakamot/wato/ablate-%j.log
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PYTHONPATH=$PWD PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
python eval_ablate.py --cfg configs/dualhead/eval_vls24.yaml \
  --ckpt /users/gnakamot/wato/runs/a5_full_20261114_2243/epoch_22.pth \
  --sessions vls24_kingst,vls24_ringday \
  --variants base,yaw_p5,yaw_m5,z_p20,z_m20,range_30,dens_50,no_intensity,no_lidar,flip_y \
  --out /users/gnakamot/wato/ablate_vls24.json 2>&1 | tail -30
