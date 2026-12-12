#!/usr/bin/env bash
# Day-3 queue (relaunched 12:10 after an OOM kill caused by buffered sensor videos): all perturbed conditions with
# generator v2. No videos in the main runs; a small separate video run at the end.
# probe = executes an ordinary frozen draw (sample 0) and logs K=8 extra samples -> doubles as a frozen repeat.
# bon = best-of-8 SELECTION baseline (not steering). adaptive = guidance only when the frozen chunk is predicted risky.
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_day3.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
while [ -f /home/behavior/ext/GPU_LOCK ] || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
run g2_adj_none 0-119 adjacent:0.005 none
run g2_adj_probe 0-119 adjacent:0.005 probe
run g2_adj_guide 0-119 adjacent:0.005 guide
run g2_adj_adapt 0-119 adjacent:0.005 adaptive
run g2_adj_bon 0-119 adjacent:0.005 bon
run g2_tow_none 0-239 tower:2 none
run g2_tow_probe 0-239 tower:2 probe
run g2_tow_guide 0-239 tower:2 guide
run g2_tow_adapt 0-239 tower:2 adaptive
run g2_tow_bon 0-239 tower:2 bon
run g2_ontop_none 0-29 ontop none
export PERMISSION=protected; run g2_ontop_prot 0-29 ontop none; unset PERMISSION
NUM_ENVS=5 run v2_adj_none 0-9 adjacent:0.005 none -- --save-sensor-obs-video
NUM_ENVS=5 run v2_adj_guide 0-9 adjacent:0.005 guide -- --save-sensor-obs-video
NUM_ENVS=5 run v2_clean_guide 0-9 none guide -- --save-sensor-obs-video
NUM_ENVS=5 run v2_clean_none 0-9 none none -- --save-sensor-obs-video
rm -f /home/behavior/ext/GPU_LOCK; log "queue_day3 done"; touch $TB/runs/queue_day3.DONE
