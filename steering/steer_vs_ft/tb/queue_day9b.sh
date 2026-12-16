#!/usr/bin/env bash
# After day-9: redo reach010_bon (a concurrent video run hit its queue/policy ports on Dec 15 19:14), then the
# near-base video runs. Strictly serial; video runs also on separate ports as a second guard.
set -u
TB=/home/behavior/ext/toyblocks; L=$TB/runs/queue_day9.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
until [ -f $TB/runs/queue_day9.DONE ]; do sleep 60; done
log "start reach010_bon_r (redo)"; /home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb/run_eval.sh reach010_bon_r 0-119 reach:0.10 bon; log "done reach010_bon_r"
export NUM_ENVS=3 POLICY_PORT=8100 QUEUE_PORT=8101
/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb/run_eval.sh vid_reach14_none 0,4,6 reach:0.14 none --save-sensor-obs-video
/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb/run_eval.sh vid_reach14_adapt 0,4,6 reach:0.14 adaptive --save-sensor-obs-video
log "queue_day9b done"; touch $TB/runs/queue_day9b.DONE
