#!/usr/bin/env bash
# Diagnostic runs with per-episode sensor videos (why is the inserted neighbour knocked during the pick?).
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_video.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
while [ -f /home/behavior/ext/GPU_LOCK ] || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
run v_adj005_none 0-29 adjacent:0.005 none -- --save-sensor-obs-video
run v_adj005_gt 0-29 adjacent:0.005 guide+trajopt -- --save-sensor-obs-video
run v_tower2_none 0-119 tower:2 none -- --save-sensor-obs-video
rm -f /home/behavior/ext/GPU_LOCK; log "queue_video done"; touch $TB/runs/queue_video.DONE
