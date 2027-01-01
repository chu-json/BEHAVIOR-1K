#!/usr/bin/env bash
# Confirmation of the 25% blend on ToyBlocks TEST scenes 0-499 (splits/confirm_test.json; never evaluated or trained on before), then
# second runs of the blends on the dev scenes. Plan + predictions: RESEARCH_LOG.md 2027-01-01. Waits for queue_replay2. Restart-safe.
# Test runs are named t_* and must never be paired with Val runs (episode numbers mean different scenes).
set -u
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; TB=/home/behavior/ext/toyblocks; R=$TB/runs; L=$R/queue_confirm.log
until [ -e $R/queue_replay2.DONE ]; do
  systemctl --user is-active -q tb-replay2 || { [ -e $R/queue_replay2.DONE ] && break; echo "tb-replay2 stopped before the end"; exit 1; }
  sleep 120
done
exec 9>$R/queue_confirm.lock; flock -n 9 || { echo "already running"; exit 1; }
PY=$TB/repo/.venv/bin/python; TEST=$TB/data/toyblocks-data/Easy/Test/Easy_Test_1k
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
FZ=$TB/models/maniflow-tb/checkpoints/steps_200000_model.safetensors
SP=$(ls $(ls -td $TB/runs_ft/ftadj-* | head -1)/checkpoints/steps_16000_model.safetensors)
RC=$(ls $(ls -td $TB/runs_ft/ftadjcl-* | head -1)/checkpoints/steps_16000_model.safetensors)
bl() { echo $TB/runs_ft/interp_ftadj_a$1/checkpoints/steps_16000_model.safetensors; }
for c in "$FZ" "$SP" "$RC" "$(bl 25)" "$(bl 50)" "$(bl 75)"; do [ -f "$c" ] || { log "ABORT: missing $c"; exit 1; }; done
eps() { $PY -c "import json;print(','.join(map(str,json.load(open('$H/../splits/confirm_test.json'))['$1'])))"; }
one() {  # NAME EPS PERTURB MODE   (env CK = checkpoint, DS = dataset or empty for Val)
  local c t; c=$($PY $H/check_run.py $1) && { log "skip $1 ($c)"; return; }
  for t in 1 2; do
    nvidia-smi -L >/dev/null 2>&1 || { log "ABORT: GPU not available"; exit 2; }
    [ -e $R/$1 ] && mv $R/$1 $R/$1.incomplete.$(date +%m%d%H%M%S)
    log "start $1 (try $t)"; DATASET=$DS MODEL_PATH=$CK timeout -k 60 3h $H/run_eval.sh "$@" 9>&-
    c=$($PY $H/check_run.py $1) && { log "done $1 ($c)"; return; }
    log "INCOMPLETE $1 ($c)"
  done
  log "GAVE UP $1"
}
declare -A PT=([adj5]=adjacent:0.005 [reach14]=reach:0.14 [tow3]=tower:3 [clean]=none)
t() {  # ARM CKPT MODE SUFFIX FAMILIES...
  local a=$1 m=$3 x=$4 l=none f; CK=$2; DS=$TEST; shift 4; [ $m = adaptive ] && l=adapt
  for f in "$@"; do one t_${a}_${f}_$l$x $(eps $f) ${PT[$f]} $m; done
}
ALL="adj5 tow3 reach14 clean"
t fz "$FZ" none "" $ALL;        t interp25 "$(bl 25)" none "" $ALL;    t fz "$FZ" adaptive "" $ALL
t fz "$FZ" none _r2 $ALL;       t interp25 "$(bl 25)" none _r2 $ALL
t ftadjcl16k "$RC" none "" $ALL; t ftadj16k "$SP" none "" $ALL;        t interp25 "$(bl 25)" adaptive "" adj5 tow3
touch $R/queue_confirm.TEST; log "test part done"
DS=""
for a in 25 50 75; do
  CK=$(bl $a); p=interp$a
  one ${p}_adj5_none_r2 0-119 adjacent:0.005 none; one ${p}_reach14_none_r2 0-119 reach:0.14 none
  one ${p}_clean_none_r2 0-59 none none; one ${p}_tow3_none_r2 0-119 tower:3 none; one ${p}_tow3x_none_r2 120-209 tower:3 none
done
touch $R/queue_confirm.DONE; log "queue_confirm done"
