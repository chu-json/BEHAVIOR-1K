#!/usr/bin/env bash
# Day-3 queue: rerun every perturbed condition with the fixed generator (v2: validated geometry). Paired, >= 20 valid
# episodes per family; frozen twice (noise floor), steering arms, protected rung; videos on one frozen + one steered run.
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_day3.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
while [ -f /home/behavior/ext/GPU_LOCK ] || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
V="-- --save-sensor-obs-video"
run g2_adj_none 0-119 adjacent:0.005 none $V
run g2_adj_gt 0-119 adjacent:0.005 guide+trajopt $V
run g2_tow_none 0-239 tower:2 none $V
run g2_tow_gt 0-239 tower:2 guide+trajopt $V
run g2_ontop_none 0-29 ontop none
export PERMISSION=protected; run g2_ontop_prot 0-29 ontop none; unset PERMISSION
run g2_adj_guide 0-119 adjacent:0.005 guide
run g2_tow_guide 0-239 tower:2 guide
run g2_adj_none_r2 0-119 adjacent:0.005 none
run g2_tow_none_r2 0-239 tower:2 none
rm -f /home/behavior/ext/GPU_LOCK; log "queue_day3 done"; touch $TB/runs/queue_day3.DONE
