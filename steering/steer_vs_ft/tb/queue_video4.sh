#!/usr/bin/env bash
# Small video runs (3 scenes, near-base reach:0.14 targets) for the report gallery; small to avoid client OOM.
export NUM_ENVS=3
/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb/run_eval.sh vid_reach14_none 0,4,6 reach:0.14 none --save-sensor-obs-video
/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb/run_eval.sh vid_reach14_adapt 0,4,6 reach:0.14 adaptive --save-sensor-obs-video
touch /home/behavior/ext/toyblocks/runs/queue_video4.DONE
