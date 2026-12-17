#!/usr/bin/env bash
# FT stage 3: fine-tune ManiFlow-TB from the released checkpoint on one or more merged roots.
# Usage: ft_train.sh PREFIX STEPS DBS LR WARMUP ROOT [ROOT ...]     -> $TB/runs_ft/PREFIX-*/
# Released normalization stats are copied over every root's meta/stats.json first (FT_RECIPE pitfall 1);
# the recomputed file is kept as stats.recomputed.json. Launcher flags reproduce the released data semantics.
# torchcodec needs FFmpeg 7 shared libs; none are installed system-wide, so $TB/ffmpeg7_libs links the copies bundled
# in PyAV (av.libs) under their standard sonames. Without it every frame fails and the loader logs "Corrupt frame".
set -u
PREFIX=$1; STEPS=$2; DBS=$3; LR=$4; WARM=$5; shift 5
# audit gate (2026-12-16): wait until the dataset audit has signed off (spec/AUDIT_OK) before training
until [ -f /home/behavior/ext/toyblocks/spec/AUDIT_OK ]; do sleep 300; done
# refuse to train on roots without both RGB video streams or a DONE marker (merge once dropped all videos)
for r in "$@"; do
  V=$(python3 -c "import json;print(sum(v.get('dtype')=='video' for v in json.load(open('$r/meta/info.json'))['features'].values()))" 2>/dev/null || echo 0)
  if [ "$V" -ne 2 ] || [ ! -f "$(dirname $r)/DONE" ]; then echo "$(date '+%F %T') $PREFIX REFUSED: $r video keys=$V DONE=$([ -f $(dirname $r)/DONE ] && echo y || echo n)" | tee -a /home/behavior/ext/toyblocks/runs_ft/train.log; exit 1; fi
done
TB=/home/behavior/ext/toyblocks; REPO=$TB/repo; PY=$REPO/.venv/bin/python
# demo drop list from the dataset audit (ft_audit.py -> ft_droplist.py); mandatory
FILTER_CFG=${FILTER_CFG:-$TB/spec/audit/ft_filter.yaml}
[ -f "$FILTER_CFG" ] || { echo "$(date '+%F %T') $PREFIX REFUSED: no filter config $FILTER_CFG" | tee -a $TB/runs_ft/train.log; exit 1; }
export PYTHONPATH=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb${PYTHONPATH:+:$PYTHONPATH}
for r in "$@"; do
  [ -f $r/meta/stats.recomputed.json ] || cp $r/meta/stats.json $r/meta/stats.recomputed.json
  cp $TB/models/maniflow-tb/stats.json $r/meta/stats.json
done
cd $REPO
CMD=$(CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline HF_HUB_OFFLINE=1 $PY maniflow-tb/scripts/train_maniflow.py \
  --num_gpus_per_node 1 --run_root_dir $TB/runs_ft --user_prefix $PREFIX --data_root_dir "$@" \
  --pretrained_checkpoint $TB/models/maniflow-tb/checkpoints/steps_200000_model.safetensors \
  --filter_config $FILTER_CFG --pause_on_attempt --filter_joint_jumps 0.5 --filter_small_rotates 10 --drop_redundant_table_moves \
  --duration $STEPS --save_interval ${SAVE_INT:-$(( STEPS / 4 > 0 ? STEPS / 4 : 1 ))} --logging_frequency 25 --dbs $DBS \
  --num_workers ${WORKERS:-5} --dry_run 2>/dev/null | sed -n '/^Command:/,$p' | tail -n +2)
RUN=$(echo "$CMD" | grep -oE -- "--run_id \S+" | awk '{print $2}')
mkdir -p $TB/runs_ft/$RUN
CMD="$CMD \\
      --trainer.learning_rate.base $LR --trainer.num_warmup_steps $WARM --trainer.eval_interval 1000000"
echo "$CMD" > $TB/runs_ft/$RUN/cmd.sh
echo "$(date '+%F %T') train $RUN steps=$STEPS dbs=$DBS lr=$LR roots=$*" | tee -a $TB/runs_ft/train.log

( cd $REPO/maniflow-tb && export LD_LIBRARY_PATH=$TB/ffmpeg7_libs:$REPO/.venv/lib/python3.11/site-packages/av.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline HF_HUB_OFFLINE=1 && bash -c "$CMD" ) > $TB/runs_ft/$RUN/train_stdout.log 2>&1
echo "$(date '+%F %T') done $RUN exit $?" | tee -a $TB/runs_ft/train.log
