#!/bin/bash
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export PYTHONPATH=$PWD
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
unset CUDA_VISIBLE_DEVICES
OUT=/users/gnakamot/wato/export
echo "=== direct half export (error expected) ==="
python -u export-segmap-finetuned.py --cfg configs/dualhead/finetune_eve_map_v3.yaml \
  --ckpt runs/run-7984145a-f31a63d7/epoch_40.pth --out $OUT/head.seg.logits.fp16_direct.onnx \
  --input-shape 1,512,180,180 --logits --half 2>&1 | tail -4
echo "=== convert fp32 -> fp16 with onnxconverter-common ==="
pip install -q onnxconverter-common 2>&1 | tail -1
python -u - <<'PY'
import onnx
from onnxconverter_common import float16
m = onnx.load("/users/gnakamot/wato/export/head.seg.logits.fp32.onnx")
mp = float16.convert_float_to_float16(m, keep_io_types=False)
onnx.save(mp, "/users/gnakamot/wato/export/head.seg.logits.fp16.onnx")
i, o = mp.graph.input[0], mp.graph.output[0]
dt = {1: "float32", 10: "float16", 2: "uint8"}
print("converted:", [d.dim_value for d in i.type.tensor_type.shape.dim],
      dt.get(i.type.tensor_type.elem_type), "->",
      [d.dim_value for d in o.type.tensor_type.shape.dim],
      dt.get(o.type.tensor_type.elem_type))
print("size MB:", round(len(mp.SerializeToString()) / 1e6, 1))
PY
