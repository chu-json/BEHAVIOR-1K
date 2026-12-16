#!/usr/bin/env bash
# Day-9 queue: reach:D family (pick target moved D m nearer the robot than any training block; no support).
# Frozen x2 (none, probe) + risk-gated adaptive + best-of-8 baseline, same 0-119 scene list per D.
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_day9.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }

while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
for D in 0.14 0.10 0.06 0.0; do
  t=${D/./}
  run reach${t}_none 0-119 reach:$D none
  run reach${t}_adapt 0-119 reach:$D adaptive
  run reach${t}_probe 0-119 reach:$D probe
  run reach${t}_bon 0-119 reach:$D bon
done
rm -f /home/behavior/ext/GPU_LOCK; log "queue_day9 done"; touch $TB/runs/queue_day9.DONE
