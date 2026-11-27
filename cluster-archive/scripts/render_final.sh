#!/bin/bash
# Wait for the run-3 checkpoint, evaluate it, then render the GT-vs-model clip.
# Runs inside its own srun allocation so it survives the laptop disconnecting.
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export PYTHONPATH=$PWD
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
# MPS shard exposes a single logical device; leaving CUDA_VISIBLE_DEVICES unset is correct
export OMP_NUM_THREADS=4

R=$(ls -dt runs/run-* | head -1)
echo "[render] newest run: $R"
for i in $(seq 1 150); do
  [ -f "$R/epoch_40.pth" ] && break
  sleep 20
done
CKPT="$R/epoch_40.pth"
if [ ! -f "$CKPT" ]; then
  echo "[render] epoch_40 missing, falling back to latest.pth"
  CKPT=$(readlink -f "$R/latest.pth")
fi
echo "[render] $(date -u +%H:%M:%S) checkpoint: $CKPT"

echo "=== EVAL (held-out test5) ==="
python eval_eve_map.py --cfg configs/dualhead/finetune_eve_map_v3.yaml \
  --ckpt "$CKPT" --sessions test5 2>&1 | tee /users/gnakamot/wato/eval_v3_final.txt | tail -14

echo "=== RENDER 50 frames ==="
rm -rf /users/gnakamot/wato/clip_frames
python render_clip.py --cfg configs/dualhead/finetune_eve_map_v3.yaml \
  --ckpt "$CKPT" --frames 50 --out /users/gnakamot/wato/clip_frames 2>&1 | tail -25

echo "=== ENCODE ==="
python - <<'PY'
import glob, cv2, numpy as np
files = sorted(glob.glob("/users/gnakamot/wato/clip_frames/frame_*.png"))
print("frames:", len(files))
if files:
    im = cv2.imread(files[0])
    h, w = im.shape[:2]
    vw = cv2.VideoWriter("/users/gnakamot/wato/ringroad_finetune.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
    for f in files:
        vw.write(cv2.imread(f))
    vw.release()
    print("wrote /users/gnakamot/wato/ringroad_finetune.mp4", w, h)
PY
ls -la /users/gnakamot/wato/ringroad_finetune.mp4 2>/dev/null
echo "[render] done $(date -u +%H:%M:%S)"
