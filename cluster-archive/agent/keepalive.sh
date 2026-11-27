#!/bin/bash
# cron: start the worker if it is not running. Survives logout, reboot, crashes.
A=/users/gnakamot/wato/agent
mkdir -p "$A"/{queue,done,failed,logs}
if pgrep -f "$A/worker.sh" >/dev/null 2>&1; then exit 0; fi
tmux kill-session -t wato 2>/dev/null
tmux new-session -d -s wato "bash $A/worker.sh"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) keepalive started worker" >> "$A/logs/keepalive.log"
