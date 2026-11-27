#!/bin/bash
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export PYTHONPATH=$PWD
unset CUDA_VISIBLE_DEVICES
CFG=configs/dualhead/finetune_eve_map_v3.yaml
CKPT=runs/run-7984145a-f31a63d7/epoch_40.pth
IN=/users/gnakamot/wato/export/head_input.npy
OUT=/users/gnakamot/wato/export
for spec in "t30:--threshold 0.30" "t20:--threshold 0.20" "t10:--threshold 0.10" \
            "pc:--thresholds 0.05,0.02,0.50,0.02,0.50,0.26"; do
  name=${spec%%:*}; flags=${spec#*:}
  echo "### $name ($flags)"
  python -u export-segmap-finetuned.py --cfg $CFG --ckpt $CKPT \
    --out $OUT/head.seg.360.$name.onnx --input-shape 1,512,360,360 \
    --input-npy $IN --device cpu $flags --validate 2>&1 \
    | grep -E "head:|wrote|flips|parity|OK|FAIL" | tail -4
done
