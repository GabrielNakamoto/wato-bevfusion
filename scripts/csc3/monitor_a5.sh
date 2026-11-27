#!/bin/bash
# Continuous monitor for the A5 run.
#
# Every INTERVAL seconds it appends one status line to <RUN>/monitor.log and
# rewrites <RUN>/MONITOR_STATUS. It resubmits the run ONLY when no job named
# `a5` is RUNNING or PENDING (a chained successor counts as PENDING, so this
# does not race the in-job self-chain). It never kills a running job; stale
# activity is reported as a warning.
#
#   tmux new-session -d -s a5monitor \
#     "bash scripts/csc3/monitor_a5.sh <RUN>"
set -uo pipefail

ROOT="${ROOT:-/users/gnakamot/wato}"
REPO="${REPO:-$ROOT/repo/wato-bevfusion}"
ONCE=0
RUN=""
for arg in "$@"; do
  case "$arg" in
    --once) ONCE=1 ;;
    *) RUN="$arg" ;;
  esac
done
[ -n "$RUN" ] || { echo "usage: monitor_a5.sh [--once] RUN_DIR" >&2; exit 2; }
USER="$(id -un)"
MAX_EPOCHS="${MAX_EPOCHS:-22}"
INTERVAL="${INTERVAL:-120}"
STALE_MIN="${STALE_MIN:-25}"
JOB_NAME="${JOB_NAME:-a5}"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-scripts/csc3/a5_resilient_1gpu.sbatch}"
LOG="$RUN/monitor.log"

mkdir -p "$RUN"
exec 9>"$RUN/.monitor.lock"
if ! flock -n 9; then
  echo "$(date '+%F %T') another monitor holds $RUN/.monitor.lock; exiting"
  exit 0
fi

log() {
  local line
  line="$(date '+%F %T') $*"
  echo "$line" >> "$LOG"
  echo "$line" > "$RUN/MONITOR_STATUS"
}

active_job() {
  # %T is the long state (RUNNING/PENDING); %t would be the short code (R/PD).
  squeue -u "$USER" -h -o '%i %j %T %R' 2>/dev/null \
    | awk -v j="$JOB_NAME" '$2 == j && ($3 == "RUNNING" || $3 == "PENDING" || $3 == "COMPLETING" || $3 == "CONFIGURING") { print; exit }'
}

log "monitor start run=$RUN interval=${INTERVAL}s job=$JOB_NAME script=$SBATCH_SCRIPT"

while true; do
  if [ -f "$RUN/epoch_${MAX_EPOCHS}.pth" ] && [ -f "$RUN/eval_epoch_${MAX_EPOCHS}.json" ]; then
    log "COMPLETE: epoch_${MAX_EPOCHS} + eval present; monitor exiting"
    exit 0
  fi

  latest="none"
  [ -e "$RUN/latest.pth" ] && latest="$(basename "$(readlink -f "$RUN/latest.pth")")"
  disk="$(df -h "$RUN" 2>/dev/null | awk 'NR==2 {print $4}')"

  line="$(active_job)"
  if [ -n "$line" ]; then
    jid="$(echo "$line" | awk '{print $1}')"
    st="$(echo "$line" | awk '{print $3}')"
    newest="$(ls -t "$RUN"/slurm-*.log 2>/dev/null | head -1)"
    age=-1
    if [ -n "$newest" ]; then
      age=$(( $(date +%s) - $(stat -c %Y "$newest") ))
    fi
    log "job $jid $st latest=$latest log_age=${age}s disk=$disk"
    if [ "$st" = "RUNNING" ] && [ "$age" -gt $(( STALE_MIN * 60 )) ]; then
      log "WARNING: job $jid RUNNING but $newest is ${age}s old (> ${STALE_MIN}m)"
    fi
  else
    sleep 2
    if [ -n "$(active_job)" ]; then
      log "a job appeared during the check; not submitting"
    else
      log "NO ACTIVE $JOB_NAME JOB (latest=$latest); submitting $SBATCH_SCRIPT"
      out="$(cd "$REPO" && sbatch --chdir="$REPO" --output="$RUN/slurm-%j.log" \
        --export=ALL,RUN="$RUN",ROOT="$ROOT" "$SBATCH_SCRIPT" 2>&1)"
      log "sbatch: $out"
    fi
  fi

  [ "$ONCE" = "1" ] && exit 0
  sleep "$INTERVAL"
done
