#!/usr/bin/env bash
# Video queue: the same 10 scenes per family recorded under every arm we try (5 envs, sensor-obs video on), for
# annotated example clips in the report. Not used for statistics (n=10).
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_video.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
export NUM_ENVS=5
run() { log "start $*"; $H/run_eval.sh "$@" -- --save-sensor-obs-video; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
run vid_adj_none 0-9 adjacent:0.005 none
run vid_adj_adapt 0-9 adjacent:0.005 adaptive
STEER_TARGET=1 STEER_EXTRA="--steer.mode-w 0.3" run vid_adj_gmode 0-9 adjacent:0.005 adaptive
run vid_adj_guide 0-9 adjacent:0.005 guide
run vid_adj_bon 0-9 adjacent:0.005 bon
run vid_tow3_none 0-15 tower:3 none
run vid_tow3_adapt 0-15 tower:3 adaptive
run vid_tow3_bon 0-15 tower:3 bon
run vid_clean_none 0-9 none none
run vid_clean_adapt 0-9 none adaptive
run vid_ontop_none 0-9 ontop none
rm -f /home/behavior/ext/GPU_LOCK; log "queue_video done"; touch $TB/runs/queue_video.DONE
