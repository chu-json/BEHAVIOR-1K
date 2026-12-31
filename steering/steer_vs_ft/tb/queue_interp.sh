#!/usr/bin/env bash
# Weight interpolation frozen <-> FT-Adj 16k (IDEAS 4.1), after queue_ftfill. One run per alpha and family on the dev scenes, steering
# off; then steering on neighbour + tower. Checkpoints: tb/interp_ckpt.py. Restart-safe like queue_ftfill.
set -u
until [ -e /home/behavior/ext/toyblocks/runs/queue_ftfill.D ]; do
  systemctl --user is-active -q tb-ftfill || { [ -e /home/behavior/ext/toyblocks/runs/queue_ftfill.D ] && break; echo "tb-ftfill stopped before D"; exit 1; }
  sleep 120
done
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; TB=/home/behavior/ext/toyblocks; S=$TB/spec; R=$TB/runs; L=$R/queue_interp.log
PY=$TB/repo/.venv/bin/python
exec 9>$R/queue_interp.lock; flock -n 9 || { echo "already running"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
gpu() { nvidia-smi -L >/dev/null 2>&1 || { log "ABORT: GPU not available"; exit 2; }; }
one() {  # NAME EPS PERTURB MODE [-- extra]
  local n=$1 t c
  c=$($PY $H/check_run.py $n) && { log "skip $n ($c)"; return; }
  for t in 1 2; do
    gpu; [ -e $R/$n ] && mv $R/$n $R/$n.incomplete.$(date +%m%d%H%M%S)
    log "start $n (try $t)"; MODEL_PATH=$CK timeout -k 60 3h $H/run_eval.sh "$@" 9>&-
    if c=$($PY $H/check_run.py $n); then log "done $n ($c)"; return; fi
    log "INCOMPLETE $n ($c)"
  done
  log "GAVE UP $n"
}
ck() { ls $(ls -td $TB/runs_ft/$1-* | head -1)/checkpoints/steps_$2_model.safetensors 2>/dev/null; }
use() { CK=$(ck $1 $2); [ -f "$CK" ] || { log "ABORT: no $1 step $2 checkpoint"; exit 1; }; }
FZ=$TB/models/maniflow-tb/checkpoints/steps_200000_model.safetensors
fam() {  # PREFIX MODE SUFFIX FAMILIES...
  local p=$1 m=$2 x=$3 l=none f; shift 3; [ $m = adaptive ] && l=adapt
  for f in "$@"; do case $f in
    adj5) one ${p}_adj5_$l$x 0-119 adjacent:0.005 $m;;
    clean) one ${p}_clean_$l$x 0-59 none $m;;
    reach14) one ${p}_reach14_$l$x 0-119 reach:0.14 $m;;
    tow3) one ${p}_tow3_$l$x 0-119 tower:3 $m; one ${p}_tow3x_$l$x 120-209 tower:3 $m;;
  esac; done
}
log "queue_interp start"; gpu
for a in 50 25 75; do
  CK=$TB/runs_ft/interp_ftadj_a$a/checkpoints/steps_16000_model.safetensors
  [ -f "$CK" ] || { log "ABORT: missing $CK"; exit 1; }
  fam interp$a none "" adj5 reach14 clean tow3
done
for a in 50 25 75; do
  CK=$TB/runs_ft/interp_ftadj_a$a/checkpoints/steps_16000_model.safetensors; fam interp$a adaptive "" adj5 tow3
done
# FT-Adj 8k with EMA weights: its raw 8k weights are mid cosine schedule (half the peak lr) while FT-Mix / FT-Clean 8k are fully annealed.
# Does the 8k "dip" survive averaging? (server default = raw weights, used for every other arm)
CK=$TB/runs_ft/ftadj8k_ema/checkpoints/steps_8000_model.safetensors; fam ftadj8kema none "" adj5 reach14 clean tow3
touch $R/queue_interp.DONE; log "queue_interp done"
