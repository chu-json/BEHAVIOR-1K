#!/usr/bin/env bash
# Day-4 queue: does releasing the pick target's support (stage-aware protection) remove the guidance-induced pick
# stalls on clean scenes? + adaptive / probe on clean. Starts after queue_day3.DONE (or if tb-day3 dies).
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_day4.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
until [ -f $TB/runs/queue_day3.DONE ] || ! systemctl --user is-active -q tb-day3; do sleep 120; done
rm -f /home/behavior/ext/GPU_LOCK  # day3 may have died holding it
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
export STEER_FREE_SUPPORT=1
run clean_guidesa 0-29 none guide
run g2_adj_guidesa 0-119 adjacent:0.005 guide
run g2_tow_guidesa 0-239 tower:2 guide
run clean_adaptsa 0-29 none adaptive
unset STEER_FREE_SUPPORT
# adaptive variants (checker ~1 cm optimistic -> margin gate; temporal hysteresis = escalation)
STEER_EXTRA="--steer.risk-thresh 0.015" run g2_adj_adaptm 0-119 adjacent:0.005 adaptive
STEER_EXTRA="--steer.escalate-calls 3" run g2_adj_adapte 0-119 adjacent:0.005 adaptive
STEER_EXTRA="--steer.risk-thresh 0.015" run g2_tow_adaptm 0-239 tower:2 adaptive
STEER_EXTRA="--steer.escalate-calls 3" run g2_tow_adapte 0-239 tower:2 adaptive
run clean_probe 0-29 none probe
run clean_bon 0-29 none bon
rm -f /home/behavior/ext/GPU_LOCK; log "queue_day4 done"; touch $TB/runs/queue_day4.DONE
