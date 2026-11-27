#!/bin/bash
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export PYTHONPATH=$PWD
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
export OMP_NUM_THREADS=4
R=runs/run-7984145a-f31a63d7
rm -rf /users/gnakamot/wato/clip_frames
python render_clip.py --cfg configs/dualhead/finetune_eve_map_v3.yaml \
  --ckpt $R/epoch_40.pth --frames 50 --out /users/gnakamot/wato/clip_frames 2>&1 | tail -25
python - <<'PY'
import glob, cv2
files = sorted(glob.glob("/users/gnakamot/wato/clip_frames/frame_*.png"))
print("frames:", len(files))
if files:
    im = cv2.imread(files[0]); h, w = im.shape[:2]
    vw = cv2.VideoWriter("/users/gnakamot/wato/ringroad_finetune.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
    for f in files: vw.write(cv2.imread(f))
    vw.release(); print("wrote mp4", w, h)
PY
ls -la /users/gnakamot/wato/ringroad_finetune.mp4 2>/dev/null
echo DONE
