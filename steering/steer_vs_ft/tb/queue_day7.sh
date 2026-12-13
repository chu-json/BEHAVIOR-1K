#!/usr/bin/env bash
# Day-7 queue: ablation of grasp-mode steering - mode gate ON but mode cost ~0 (mode_w 1e-6),
# so only the extra clearance-guided calls remain. Separates "more gating" from "rotation".
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_day7.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
until [ -f $TB/runs/queue_day6.DONE ] || ! systemctl --user is-active -q tb-day6; do sleep 120; done
rm -f /home/behavior/ext/GPU_LOCK
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
export STEER_TARGET=1
export STEER_EXTRA="--steer.mode-w 0.000001"
run sw_adj002_gate 0-119 adjacent:0.002 adaptive
run g2_adj_gate 0-119 adjacent:0.005 adaptive
rm -f /home/behavior/ext/GPU_LOCK; log "queue_day7 done"; touch $TB/runs/queue_day7.DONE
