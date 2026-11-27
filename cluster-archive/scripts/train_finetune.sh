#!/bin/bash
cd $HOME/wato/repo/wato-bevfusion
export PYTHONPATH=$PWD
export MASTER_HOST=localhost:29520
timeout "${1:-3000}" ~/wato/envs/bf/bin/python tools/train.py \
  configs/dualhead/finetune_eve_map.yaml --no-validate > $HOME/wato/finetune_eve.log 2>&1
echo "TRAIN DONE rc=$?"
