#!/bin/bash
#SBATCH --job-name=ft_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000_blackwell_server_edition:1
#SBATCH --time=0-02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/users/gnakamot/wato/ft_eval-%j.log
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PYTHONPATH=$PWD PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
echo "=== fine-tuned epoch_40 on the 105-frame suite"
python eval_ablate.py --cfg configs/dualhead/eval_suite.yaml \
  --ckpt /users/gnakamot/wato/epoch_40.pth --sessions kingst,ring \
  --variants base,no_lidar --out /users/gnakamot/wato/ablate_ft.json 2>&1 | tail -10
