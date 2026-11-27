#!/bin/bash
#SBATCH --job-name=lovasz
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=/users/gnakamot/wato/lovasz-%j.log
cd /users/gnakamot/wato/repo/wato-bevfusion
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export PYTHONPATH=$PWD
export MASTER_HOST=localhost:29602
python tools/train.py configs/dualhead/ft_lovasz.yaml --no-validate
