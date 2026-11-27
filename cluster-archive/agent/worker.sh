#!/bin/bash
# Persistent worker: submits queued Slurm tasks one at a time and updates the
# channel. Started by keepalive.sh inside tmux; survives SSH/laptop disconnects.
A=/users/gnakamot/wato/agent
mkdir -p "$A"/{queue,done,failed,logs}
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$A/logs/worker.log"; }

while true; do
  f=$(ls "$A"/queue/*.task 2>/dev/null | head -1)
  if [ -z "${f:-}" ]; then
    echo "idle $(date -u +%H:%M:%SZ)  queue empty" > "$A/.heartbeat"
    sleep 60; continue
  fi
  name=$(basename "$f" .task)
  if squeue -u "$(whoami)" -h -o "%j" 2>/dev/null | grep -q .; then
    echo "waiting $(date -u +%H:%M:%SZ)  slurm busy: $(squeue -u $(whoami) -h -o '%j' | tr '\n' ' ')" > "$A/.heartbeat"
    sleep 120; continue
  fi
  log "start $name"
  echo "running $name since $(date -u +%H:%M:%SZ)" > "$A/.heartbeat"
  jid=$(sbatch --parsable --chdir=/users/gnakamot/wato \
        --output="$A/logs/$name.log" "$f" 2>>"$A/logs/worker.log")
  if [ -z "${jid:-}" ]; then
    mv "$f" "$A/failed/"; log "submit FAILED $name"; continue
  fi
  log "submitted $name as $jid"
  while squeue -h -j "$jid" 2>/dev/null | grep -q .; do
    echo "running $name (job $jid) $(date -u +%H:%M:%SZ)" > "$A/.heartbeat"
    sleep 30
  done
  st=$(sacct -n -X -j "$jid" --format=State 2>/dev/null | head -1 | tr -d ' ')
  case "$st" in
    COMPLETED*) mv "$f" "$A/done/";   log "done $name ($st)" ;;
    "")         mv "$f" "$A/done/";   log "done $name (no sacct state, assuming ok)" ;;
    *)          mv "$f" "$A/failed/"; log "FAILED $name ($st)" ;;
  esac
  bash "$A/status.sh" >/dev/null 2>&1
done
