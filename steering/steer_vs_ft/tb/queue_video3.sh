#!/usr/bin/env bash
# Video queue part 3: small runs only (the client buffers every frame of a run in RAM; long tower time-outs OOM'd
# both 5-env and 2-env runs). Not used for statistics.
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_video.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
export NUM_ENVS=2
run() { log "start $*"; $H/run_eval.sh "$@" -- --save-sensor-obs-video; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
run vid_clean_none 0-4 none none
run vid_clean_adapt 0-4 none adaptive
run vid_ontop_none 0-4 ontop none
run vid_tow3_bon 0,12,15 tower:3 bon
log "queue_video3 done"; touch $TB/runs/queue_video3.DONE
