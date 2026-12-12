#!/usr/bin/env bash
# Day-1 GPU queue (steer_vs_ft): starts when the BEHAVIOR forgetting test is done and the GPU is quiet.
# Stages write /home/behavior/ext/toyblocks/runs/<name>/launch.log; overall log: runs/queue_day1.log
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb
L=$TB/runs/queue_day1.log; mkdir -p $TB/runs
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
log "waiting for forget-resume to finish and GPU < 1.5 GB"
while systemctl --user is-active -q forget-resume || \
      [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
log "GPU free"
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
run gateA_official 0-29 none official
run gateA_none 0-29 none none
run p_ontop_none 0-29 ontop none
run p_adj005_none 0-29 adjacent:0.005 none
run p_tower2_none 0-119 tower:2 none
rm -f /home/behavior/ext/GPU_LOCK
log "queue_day1 done"
touch $TB/runs/queue_day1.DONE
