#!/bin/bash
cd $HOME/wato/repo/wato-bevfusion
export PYTHONPATH=$PWD
export MASTER_HOST=localhost:29510
timeout "${1:-240}" ~/wato/envs/bf/bin/python tools/train.py \
  configs/dualhead/finetune_eve_map.yaml --no-validate > /tmp/smoke.log 2>&1
