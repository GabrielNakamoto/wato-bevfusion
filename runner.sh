#!/bin/bash
# Continuous experiment runner for csc3.
#
# Drains expqueue/*.yaml one config at a time: train -> evaluate on the held-out
# session -> append a row to expresults/results.jsonl -> move the config to
# expqueue/done/. Keeps going after a failed run so one bad config cannot stall
# the queue. Safe to stop at any time: finished configs are gone from the queue,
# unfinished ones stay and are retried on the next launch.
#
#   nohup setsid srun --gres=mps:20 -c 8 --mem=48G -t 23:00:00 bash runner.sh &
#
set -u
cd /users/gnakamot/wato/repo/wato-bevfusion
export PATH=/users/gnakamot/wato/envs/bf/bin:$PATH
export PYTHONPATH=$PWD
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log
export OMP_NUM_THREADS=4
# torchpack's dist.init() reads MASTER_HOST; single-process runs still need it
export MASTER_HOST=${MASTER_HOST:-localhost:29601}
unset CUDA_VISIBLE_DEVICES   # MPS shard already exposes exactly one device

QUEUE=${QUEUE:-expqueue}
OUT=expresults
RESULTS=$OUT/results.jsonl
mkdir -p "$OUT" "$QUEUE/done"

summary() {
  python3 - "$RESULTS" <<'PY'
import json, sys, os
if not os.path.exists(sys.argv[1]):
    print("  (no results yet)"); raise SystemExit
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(f"  {'experiment':34s} {'mIoU':>6s} {'driv':>6s} {'div':>6s} {'ped':>6s} {'stop':>6s}")
for r in rows:
    p = r.get("per_class") or {}
    f = lambda k: (f"{p[k]:.3f}" if k in p else "  -  ")
    mi = f"{r['mIoU']:.3f}" if r.get("mIoU") is not None else "  -  "
    print(f"  {r['name'][:34]:34s} {mi:>6s} {f('drivable_area'):>6s} "
          f"{f('divider'):>6s} {f('ped_crossing'):>6s} {f('stop_line'):>6s}")
PY
}

while true; do
  cfg=$(ls "$QUEUE"/*.yaml 2>/dev/null | head -1)
  if [ -z "$cfg" ]; then
    echo "=== [runner] $(date -u +%H:%M:%S) queue empty"
    summary
    break
  fi
  name=$(basename "$cfg" .yaml)
  echo "=== [runner] $(date -u +%H:%M:%S) START $name"

  mapfile -t before < <(ls -d runs/run-* 2>/dev/null | sort)
  timeout "${TRAIN_TIMEOUT:-7200}" python tools/train.py "$cfg" --no-validate \
    > "$OUT/$name.train.log" 2>&1
  rc=$?
  rundir=$(comm -13 <(printf '%s\n' "${before[@]:-}" | sort) \
                    <(ls -d runs/run-* 2>/dev/null | sort) | head -1)
  echo "[runner] $name rc=$rc rundir=${rundir:-none}"

  if [ $rc -ne 0 ] || [ -z "${rundir:-}" ] || [ ! -f "$rundir/latest.pth" ]; then
    tail -6 "$OUT/$name.train.log"
    printf '{"name": "%s", "status": "train_failed", "rc": %d}\n' "$name" "$rc" >> "$RESULTS"
    mv "$cfg" "$QUEUE/done/"
    summary
    continue
  fi

  python eval_eve_map.py --cfg "$cfg" --ckpt "$rundir/latest.pth" \
    --sessions test5 > "$OUT/$name.eval.txt" 2>&1
  python3 - "$name" "$rundir" "$cfg" "$OUT/$name.eval.txt" "$RESULTS" <<'PY'
import json, re, sys
name, rundir, cfg, evalf, out = sys.argv[1:6]
txt = open(evalf).read()
m = re.search(r"mIoU@max.*=\s*([\d.]+)", txt)
per = {}
for line in txt.splitlines():
    p = line.split()
    if len(p) == 5 and p[0] in ("drivable_area", "ped_crossing", "divider", "stop_line"):
        try:
            per[p[0]] = float(p[3])
        except ValueError:
            pass
rec = {"name": name, "status": "ok",
       "mIoU": float(m.group(1)) if m else None,
       "per_class": per, "rundir": rundir, "cfg": cfg}
open(out, "a").write(json.dumps(rec) + "\n")
print("RESULT", json.dumps(rec))
PY
  mv "$cfg" "$QUEUE/done/"
  summary
done
echo "=== [runner] finished $(date -u +%H:%M:%S)"
