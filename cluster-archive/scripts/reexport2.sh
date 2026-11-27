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
for spec in "pc2:0.05,0.02,0.50,0.02,0.50,0.10" "pc3:0.03,0.02,0.50,0.02,0.50,0.08"; do
  name=${spec%%:*}; thr=${spec#*:}
  python -u export-segmap-finetuned.py --cfg $CFG --ckpt $CKPT \
    --out $OUT/head.seg.360.$name.onnx --input-shape 1,512,360,360 \
    --input-npy $IN --device cpu --thresholds "$thr" 2>&1 | grep -E "wrote|head:" | tail -2
done
ID=$(python -c "import json;print(json.load(open('/users/gnakamot/wato/vector_cache/index.json'))[0]['id'])")
python -u tools/score_onnx_variants.py /users/gnakamot/wato/export/head_input.npy \
  /users/gnakamot/wato/map_dataset/masks/$ID.npz \
  $OUT/head.seg.360.pc2.onnx $OUT/head.seg.360.pc3.onnx $OUT/head.seg.360.t10.onnx \
  $OUT/head.seg.360.t20.onnx $OUT/head.seg.360.t30.onnx 2>&1 | grep -vE "pthread_setaffinity|onnxruntime:Default" | tail -10
