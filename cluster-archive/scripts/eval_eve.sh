#!/bin/bash
# $1 = checkpoint, $2 = output tag
cd $HOME/wato/repo/wato-bevfusion
export PYTHONPATH=$PWD
R=$(ls -dt runs/run-* | head -1)
~/wato/envs/bf/bin/python eval_eve_map.py \
  --cfg configs/dualhead/finetune_eve_map_v2.yaml \
  --ckpt "$1" --sessions test5 > $HOME/wato/eval_$2.log 2>&1
tail -14 $HOME/wato/eval_$2.log
