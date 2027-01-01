#!/usr/bin/env bash
# Clips that show the specialist's moved-target loss. Waits for queue_interp (never two eval pipelines at once). Restart-safe.
# Scene rule, fixed before recording: scenes where both frozen runs solved the first pick + place and both FT-Adj 16k runs failed it
# (8 such scenes; the first five after scene 4, which already has clips), plus the only scene with the opposite pattern (62).
set -u
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; TB=/home/behavior/ext/toyblocks; R=$TB/runs; L=$R/queue_vid2.log
until [ -e $R/queue_interp.DONE ]; do
  systemctl --user is-active -q tb-interp || { [ -e $R/queue_interp.DONE ] && break; echo "tb-interp stopped before the end"; exit 1; }
  sleep 120
done
exec 9>$R/queue_vid2.lock; flock -n 9 || { echo "already running"; exit 1; }
PY=$TB/repo/.venv/bin/python
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
FZ=$TB/models/maniflow-tb/checkpoints/steps_200000_model.safetensors
SP=$(ls $(ls -td $TB/runs_ft/ftadj-* | head -1)/checkpoints/steps_16000_model.safetensors)
[ -f "$FZ" ] && [ -f "$SP" ] || { log "ABORT: checkpoint missing"; exit 1; }
one() {  # NAME CKPT MODE
  local c; c=$($PY $H/check_run.py $1) && { log "skip $1 ($c)"; return; }
  nvidia-smi -L >/dev/null 2>&1 || { log "ABORT: GPU not available"; exit 2; }
  [ -e $R/$1 ] && mv $R/$1 $R/$1.incomplete.$(date +%m%d%H%M%S)
  log "start $1"; MODEL_PATH=$2 timeout -k 60 2h $H/run_eval.sh $1 7,13,16,45,51,62 reach:0.14 $3 -- --save-sensor-obs-video 9>&-
  c=$($PY $H/check_run.py $1); log "end $1 ($c)"
}
export NUM_ENVS=2
one vid_reach14b_none "$FZ" none; one vid_reach14b_adapt "$FZ" adaptive; one vid_reach14b_ftadj16k "$SP" none
touch $R/queue_vid2.DONE; log "queue_vid2 done"
