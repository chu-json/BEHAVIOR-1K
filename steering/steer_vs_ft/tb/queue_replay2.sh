#!/usr/bin/env bash
# Complete steering on FT-Adj+Clean 16k (second neighbour + tower runs; clean + moved target). Waits for queue_vid2. Restart-safe.
set -u
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; TB=/home/behavior/ext/toyblocks; R=$TB/runs; L=$R/queue_replay2.log
until [ -e $R/queue_vid2.DONE ]; do
  systemctl --user is-active -q tb-vid2 || { [ -e $R/queue_vid2.DONE ] && break; echo "tb-vid2 stopped before the end"; exit 1; }
  sleep 120
done
exec 9>$R/queue_replay2.lock; flock -n 9 || { echo "already running"; exit 1; }
PY=$TB/repo/.venv/bin/python
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
CK=$(ls $(ls -td $TB/runs_ft/ftadjcl-* | head -1)/checkpoints/steps_16000_model.safetensors)
[ -f "$CK" ] || { log "ABORT: checkpoint missing"; exit 1; }
one() {  # NAME EPS PERTURB
  local c t; c=$($PY $H/check_run.py $1) && { log "skip $1 ($c)"; return; }
  for t in 1 2; do
    nvidia-smi -L >/dev/null 2>&1 || { log "ABORT: GPU not available"; exit 2; }
    [ -e $R/$1 ] && mv $R/$1 $R/$1.incomplete.$(date +%m%d%H%M%S)
    log "start $1 (try $t)"; MODEL_PATH=$CK timeout -k 60 3h $H/run_eval.sh $1 $2 $3 adaptive 9>&-
    c=$($PY $H/check_run.py $1) && { log "done $1 ($c)"; return; }
    log "INCOMPLETE $1 ($c)"
  done
  log "GAVE UP $1"
}
p=ftadjcl16k
one ${p}_adj5_adapt_r2 0-119 adjacent:0.005; one ${p}_tow3_adapt_r2 0-119 tower:3; one ${p}_tow3x_adapt_r2 120-209 tower:3
one ${p}_reach14_adapt 0-119 reach:0.14; one ${p}_clean_adapt 0-59 none
touch $R/queue_replay2.DONE; log "queue_replay2 done"
