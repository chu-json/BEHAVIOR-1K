#!/usr/bin/env bash
# 2026-12-31: complete the fine-tuning evaluation, then the clean-replay arm. Strictly serial; safe to restart (complete
# runs are skipped, incomplete ones are moved aside). Phase markers: runs/queue_ftfill.{A,B,C,D}.
#  A  FT-Adj 16k: second unsteered repeat on every family; steering on every family (2 runs on neighbour + tower)
#  B  FT-Adj 16k videos on the report's gallery scenes (not used for statistics)
#  C  steering on FT-Mix / FT-Clean / FT-Adj 8k where missing, second clean runs, frozen steering repeats
#  D  FT-Adj+Clean (neighbour + clean demos): does clean replay prevent the generalisation loss? Its neighbour exposure at
#     16k steps is about that of FT-Adj at 8k (each root has ~half the samples), so compare both at equal steps and exposure.
set -u
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; TB=/home/behavior/ext/toyblocks; S=$TB/spec; R=$TB/runs; L=$R/queue_ftfill.log
PY=$TB/repo/.venv/bin/python
exec 9>$R/queue_ftfill.lock; flock -n 9 || { echo "already running"; exit 1; }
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
log "queue_ftfill start"; gpu; touch $R/queue_ftfill.RESUME_ON_BOOT
# A
use ftadj 16000
fam ftadj16k none _r2 adj5 reach14 tow3 clean
fam ftadj16k adaptive _r2 adj5
fam ftadj16k adaptive "" tow3 reach14 clean
fam ftadj16k adaptive _r2 tow3
touch $R/queue_ftfill.A; log "phase A done"
# B
export NUM_ENVS=2
one vid_clean_ftadj16k 0-4 none none -- --save-sensor-obs-video
one vid_adj_ftadj16k 0-9 adjacent:0.005 none -- --save-sensor-obs-video
one vid_reach14_ftadj16k 0,4,6 reach:0.14 none -- --save-sensor-obs-video
one vid_tow3a_ftadj16k 0-7 tower:3 none -- --save-sensor-obs-video
one vid_tow3b_ftadj16k 8-15 tower:3 none -- --save-sensor-obs-video
unset NUM_ENVS; touch $R/queue_ftfill.B; log "phase B done"
# C
use ftclean 8000; fam ftclean adaptive "" adj5 tow3 reach14 clean; fam ftclean adaptive _r2 adj5 tow3
use ftmix 8000;   fam ftmix adaptive "" tow3 reach14 clean; fam ftmix adaptive _r2 adj5 tow3
use ftadj 8000;   fam ftadj8k adaptive "" tow3 clean; fam ftadj8k adaptive _r2 tow3
CK=$FZ; one fz_clean_adapt 0-59 none adaptive; one sw_tow3_adapt_r2 0-239 tower:3 adaptive; one reach014_adapt_r2 0-119 reach:0.14 adaptive
for a in ftmix ftclean; do use $a 8000; one ${a}_clean2_none_r2 30-59 none none; done
touch $R/queue_ftfill.C; log "phase C done"
# D
if [ -z "$(ck ftadjcl 16000)" ]; then
  gpu; log "train ftadjcl"; SAVE_INT=2000 $H/ft_train.sh ftadjcl 16000 16 3e-5 200 $S/ft_adj5/merged_rgb $S/ft_clean/merged_rgb 9>&-
fi
use ftadjcl 16000; fam ftadjcl16k none "" adj5 reach14 clean tow3; fam ftadjcl16k none _r2 adj5 reach14 clean tow3
fam ftadjcl16k adaptive "" adj5 tow3
use ftadjcl 8000; fam ftadjcl8k none "" adj5 reach14 clean tow3
touch $R/queue_ftfill.D; rm -f $R/queue_ftfill.RESUME_ON_BOOT; log "queue_ftfill done"
