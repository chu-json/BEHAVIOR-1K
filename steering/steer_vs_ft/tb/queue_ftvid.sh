#!/usr/bin/env bash
# After queue_ft: videos of the fine-tuned arms on the same gallery scenes as the frozen/steering clips
# (side-by-side comparison in the report). Not used for statistics. Own ports (never 8000/8001).
set -u
TB=/home/behavior/ext/toyblocks; S=$TB/spec; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_ftvid.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
until [ -f $S/QUEUE_FT.DONE ]; do sleep 300; done
# extra paired stats eval first: sw_tow3_* / g2_tow_* used tower scenes up to Val 209; the FT drop list excludes the
# problems of every eval-touched episode, so FT arms are evaluated on 120-209 too (stats, own ports, 8 envs)
for arm in ftmix ftclean; do
  R=$(ls -td $TB/runs_ft/$arm-* | head -1); CK=$(ls $R/checkpoints/steps_8000_model.safetensors 2>/dev/null || ls -t $R/checkpoints/*.safetensors | head -1)
  [ -f "$CK" ] || continue
  for rep in "" _r2; do
    POLICY_PORT=8100 QUEUE_PORT=8101 MODEL_PATH=$CK $H/run_eval.sh ${arm}_tow3x_none$rep 120-209 tower:3 none
    log "done ${arm}_tow3x_none$rep: $(tail -1 $TB/runs/${arm}_tow3x_none$rep/launch.log)"
  done
done
export NUM_ENVS=2 POLICY_PORT=8100 QUEUE_PORT=8101
for arm in ftmix ftclean; do
  R=$(ls -td $TB/runs_ft/$arm-* | head -1); CK=$(ls $R/checkpoints/steps_8000_model.safetensors 2>/dev/null || ls -t $R/checkpoints/*.safetensors | head -1)
  [ -f "$CK" ] || { log "no checkpoint for $arm"; continue; }
  v() { log "start $1"; MODEL_PATH=$CK $H/run_eval.sh "$@" -- --save-sensor-obs-video; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
  v vid_clean_$arm 0-4 none none
  v vid_adj_$arm 0-9 adjacent:0.005 none
  v vid_reach14_$arm 0,4,6 reach:0.14 none
  v vid_tow3a_$arm 0-7 tower:3 none
  v vid_tow3b_$arm 8-15 tower:3 none
done
log "queue_ftvid done"; touch $TB/runs/queue_ftvid.DONE
