#!/usr/bin/env bash
# Fine-tune arm, end to end and strictly serial (two Isaac streams OOM'd the 24 GB GPU on Dec 15 23:16):
#  1. expert data per family from Val 200-999 (disjoint from eval scenes 0-119), RGB-only merges
#  2. train FT-mix (3 perturbed families + clean) and FT-clean (clean only, same budget: controls for "any extra
#     fine-tuning on this scene distribution")
#  3. evaluate both checkpoints, frozen (no steering), 2 repeats, on the same eval scenes as the steering arms.
set -u
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; TB=/home/behavior/ext/toyblocks; S=$TB/spec; L=$S/queue_ft.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
eps() { python3 -c "import json,sys;e=[json.loads(l)['episode_index'] for l in open(sys.argv[1])];print(','.join(map(str,e[:int(sys.argv[2])])))" $1 $2; }
export EXEC_ENVS=${EXEC_ENVS:-21}
log "data start (EXEC_ENVS=$EXEC_ENVS)"
[ -f $S/ft_reach14/DONE ] || $H/ft_family.sh ft_reach14 reach:0.14 "$(eps $S/reach14_served.jsonl 999)" 2 8012
[ -f $S/ft_adj5/DONE ]    || $H/ft_family.sh ft_adj5 adjacent:0.005 "$(eps $S/served_adjacent_0.005.jsonl 999)" 2 8012
[ -f $S/ft_tow3/DONE ]    || $H/ft_family.sh ft_tow3 tower:3 "$(eps $S/served_tower_3.jsonl 999)" 4 8012
[ -f $S/ft_clean/DONE ]   || $H/ft_family.sh ft_clean none "$(eps $S/served_none.jsonl 150)" 1 8012
log "data done: $(for f in ft_reach14 ft_adj5 ft_tow3 ft_clean; do echo -n "$f=$(grep -oE 'Episodes: [0-9]+' $S/$f/family.log | tail -1) "; done)"
STEPS=${STEPS:-8000}; DBS=${DBS:-16}
$H/ft_train.sh ftmix $STEPS $DBS 3e-5 200 $S/ft_reach14/merged_rgb $S/ft_adj5/merged_rgb $S/ft_tow3/merged_rgb $S/ft_clean/merged_rgb
$H/ft_train.sh ftclean $STEPS $DBS 3e-5 200 $S/ft_clean/merged_rgb
log "training done: $(tail -2 $TB/runs_ft/train.log | tr '\n' ' ')"
for arm in ftmix ftclean; do
  R=$(ls -td $TB/runs_ft/$arm-* | head -1); CK=$(ls $R/checkpoints/steps_${STEPS}_model.safetensors 2>/dev/null || ls -t $R/checkpoints/*.safetensors | head -1)
  [ -f "$CK" ] || { log "no checkpoint for $arm"; continue; }
  log "eval $arm ckpt=$CK"
  for rep in "" _r2; do
    MODEL_PATH=$CK $H/run_eval.sh ${arm}_reach14_none$rep 0-119 reach:0.14 none
    MODEL_PATH=$CK $H/run_eval.sh ${arm}_adj5_none$rep 0-119 adjacent:0.005 none
    MODEL_PATH=$CK $H/run_eval.sh ${arm}_tow3_none$rep 0-119 tower:3 none
    MODEL_PATH=$CK $H/run_eval.sh ${arm}_clean_none$rep 0-29 none none
  done
done
log "queue_ft done"; touch $S/QUEUE_FT.DONE
