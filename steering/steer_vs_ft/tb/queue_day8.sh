#!/usr/bin/env bash
# Day-8 queue: repeats to firm up grasp-mode vs clearance-only guidance (single runs so far) at 2 and 5 mm.
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_day8.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
until [ -f $TB/runs/queue_day7.DONE ] || ! systemctl --user is-active -q tb-day7; do sleep 120; done
rm -f /home/behavior/ext/GPU_LOCK
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
export STEER_TARGET=1
STEER_EXTRA="--steer.mode-w 0.3" run sw_adj002_gmode_r2 0-119 adjacent:0.002 adaptive
STEER_EXTRA="--steer.mode-w 0.3" run g2_adj_gmode_r2 0-119 adjacent:0.005 adaptive
run sw_adj002_adapt_r2 0-119 adjacent:0.002 adaptive
run g2_adj_adapt_r2 0-119 adjacent:0.005 adaptive
rm -f /home/behavior/ext/GPU_LOCK; log "queue_day8 done"; touch $TB/runs/queue_day8.DONE
