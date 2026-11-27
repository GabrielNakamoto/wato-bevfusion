#!/bin/bash
cd $HOME/wato/repo/wato-bevfusion
export PYTHONPATH=$PWD
export MASTER_HOST=localhost:29540
timeout "${1:-3000}" ~/wato/envs/bf/bin/python tools/train.py \
  configs/dualhead/finetune_eve_map_v3.yaml --no-validate > $HOME/wato/finetune_v3.log 2>&1
echo "TRAIN_V3 rc=$?"
