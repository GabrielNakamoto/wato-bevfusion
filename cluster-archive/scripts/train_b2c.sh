#!/bin/bash
set -u
cd /users/gnakamot/wato
export PATH=/users/gnakamot/wato/envs/gen/bin:$PATH
export HF_HOME=/users/gnakamot/wato/hf
export HF_HUB_DISABLE_PROGRESS_BARS=1
python -u train_bev2cam.py --data /users/gnakamot/wato/bev2cam \
  --out /users/gnakamot/wato/bev2cam_ckpt --steps 1500 --batch 4 > /users/gnakamot/wato/train_b2c.log 2>&1
echo TRAIN_B2C_EXIT=$? >> /users/gnakamot/wato/train_b2c.log
