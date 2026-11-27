#!/bin/bash
# External submitter for the A5 run: re-arms batch/job and eval watcher.
#
# csc3 has no usable crond, so a login-side loop is the only thing that can
# survive a killed allocation. This loop ONLY submits; it never runs training
# on the login node (that fails with "ProcessGroupNCCL ... no GPUs found").
#
#   setsid nohup bash scripts/csc3/a5_submit_loop.sh <RUN_DIR> \
#     > <RUN_DIR>/submit_loop.log 2>&1 &
#
# Exits once epoch_<MAX_EPOCHS>.pth and its eval JSON exist.
set -uo pipefail

ROOT="${ROOT:-/users/gnakamot/wato}"
REPO="${REPO:-$ROOT/repo/wato-bevfusion}"
RUN="${1:?usage: a5_submit_loop.sh RUN_DIR}"
MAX_EPOCHS="${MAX_EPOCHS:-22}"
SLEEP="${SLEEP:-120}"
JOB_NAME="${JOB_NAME:-a5}"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-scripts/csc3/a5_resilient_1gpu.sbatch}"
# A concurrent eval now shares the only GPU, so it is off by default; the
# sbatch job runs the final eval in-allocation instead.
WATCH_EVAL="${WATCH_EVAL:-0}"
WATCH_GPU="${WATCH_GPU:-0}"

mkdir -p "$RUN"
exec 9>"$RUN/.submit_loop.lock"
if ! flock -n 9; then
  echo "$(date '+%F %T') another submitter holds $RUN/.submit_loop.lock; exiting"
  exit 0
fi

log() { echo "$(date '+%F %T') $*"; }
log "submit loop start run=$RUN max_epochs=$MAX_EPOCHS script=$SBATCH_SCRIPT"

active_state() {
  squeue -u "$USER" -h -o '%j %T' 2>/dev/null \
    | awk -v j="$JOB_NAME" '$1 == j && ($2 == "RUNNING" || $2 == "PENDING") { print $2; exit }'
}

running_jobid() {
  squeue -u "$USER" -h -o '%i %j %T' 2>/dev/null \
    | awk -v j="$JOB_NAME" '$2 == j && $3 == "RUNNING" { print $1; exit }'
}

ensure_watcher() {
  [ "$WATCH_EVAL" = "1" ] || return 0
  pgrep -f "watch_eval_slurm.sh $RUN" >/dev/null 2>&1 && return 0
  local jid
  jid="$(running_jobid)"
  [ -n "$jid" ] || return 0
  log "no eval watcher for job $jid; starting one"
  GPU="$WATCH_GPU" setsid nohup bash "$REPO/scripts/csc3/watch_eval_slurm.sh" "$RUN" "$jid" 2 15 22 \
    >> "$RUN/watch_eval.log" 2>&1 &
}

cd "$REPO" || exit 1

while true; do
  if [ -f "$RUN/epoch_${MAX_EPOCHS}.pth" ] && [ -f "$RUN/eval_epoch_${MAX_EPOCHS}.json" ]; then
    log "epoch_${MAX_EPOCHS} and its eval are present; submitter exiting"
    exit 0
  fi

  state="$(active_state)"
  if [ -n "$state" ]; then
    ensure_watcher
    log "a5 job active ($state); waiting"
    sleep "$SLEEP"
    continue
  fi

  log "no a5 job running or pending; submitting $SBATCH_SCRIPT"
  out="$(sbatch --chdir="$REPO" --output="$RUN/slurm-%j.log" \
      --export=ALL,RUN="$RUN",ROOT="$ROOT" "$SBATCH_SCRIPT" 2>&1)"
  log "sbatch: $out"
  sleep "$SLEEP"
done
