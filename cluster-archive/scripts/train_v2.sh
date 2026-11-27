#!/bin/bash
cd $HOME/wato/repo/wato-bevfusion
export PYTHONPATH=$PWD
export MASTER_HOST=localhost:29530
timeout "${1:-2400}" ~/wato/envs/bf/bin/python tools/train.py \
  configs/dualhead/finetune_eve_map_v2.yaml --no-validate > $HOME/wato/finetune_v2.log 2>&1
echo "TRAIN_V2 rc=$?"
