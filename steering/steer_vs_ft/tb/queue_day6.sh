#!/usr/bin/env bash
# Day-6 queue: grasp-MODE steering (adaptive gate + guidance that rotates the closing axis parallel to a near
# neighbour, steer_server mode_w). Same seeds/scenes as the sw_adj* / g2_adj adaptive runs -> paired contrast that
# differs only in the grasp-mode term. Gap levels where the feasibility model says the rotated grasp is needed.
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_day6.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
until [ -f $TB/runs/queue_day5.DONE ] || ! systemctl --user is-active -q tb-day5; do sleep 120; done
rm -f /home/behavior/ext/GPU_LOCK
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
export STEER_TARGET=1
export STEER_EXTRA="--steer.mode-w 0.3"
run sw_adj002_gmode 0-119 adjacent:0.002 adaptive
run g2_adj_gmode 0-119 adjacent:0.005 adaptive
run sw_adj01_gmode 0-119 adjacent:0.01 adaptive
run sw_adj02_gmode 0-119 adjacent:0.02 adaptive
rm -f /home/behavior/ext/GPU_LOCK; log "queue_day6 done"; touch $TB/runs/queue_day6.DONE
