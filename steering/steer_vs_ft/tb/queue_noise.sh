#!/usr/bin/env bash
# Noise floor: repeat clean gate runs (official vs our stack, mode none) to separate stack effects from GPU-physics
# nondeterminism. Starts after queue_day2.DONE. Log: runs/queue_noise.log
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_noise.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
until [ -f $TB/runs/queue_day2.DONE ] || ! systemctl --user is-active -q tb-day2; do sleep 120; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
run p_tower2_none 0-119 tower:2 none
run p_adj005_none_r2 0-49 adjacent:0.005 none
run gateA_official_r2 0-29 none official
run gateA_none_r2 0-29 none none
run gateA_official_r3 0-29 none official
run gateA_none_r3 0-29 none none
rm -f /home/behavior/ext/GPU_LOCK; log "queue_noise done"; touch $TB/runs/queue_noise.DONE
