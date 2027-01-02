#!/usr/bin/env bash
# POST HOC (decided after seeing the first Test results, RESEARCH_LOG.md 2027-01-02): second Test runs for the arms that had one, steering first.
# Same scenes as queue_confirm (splits/confirm_test.json). Waits for queue_confirm. Restart-safe. t_* runs never pair with Val runs.
set -u
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; TB=/home/behavior/ext/toyblocks; R=$TB/runs; L=$R/queue_test2.log
until [ -e $R/queue_confirm.DONE ]; do
  systemctl --user is-active -q tb-confirm || { [ -e $R/queue_confirm.DONE ] && break; echo "tb-confirm stopped before the end"; exit 1; }
  sleep 120
done
exec 9>$R/queue_test2.lock; flock -n 9 || { echo "already running"; exit 1; }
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
t fz "$FZ" adaptive _r2 $ALL
t ftadjcl16k "$RC" none _r2 $ALL; t ftadj16k "$SP" none _r2 $ALL; t interp25 "$(bl 25)" adaptive _r2 adj5 tow3
touch $R/queue_test2.DONE; log "queue_test2 done"
