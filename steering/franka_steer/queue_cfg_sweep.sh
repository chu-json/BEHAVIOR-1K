#!/usr/bin/env bash
# Annotation guidance strength sweep on the box+10%-unboxed policy (choice_boxtf): w = 1 and w = 0 are eval_boxtf and
# eval_boxtf_noannot from e1v2; this adds the in-between and extrapolated weights. Runs after the stageb unit.
set -u
cd /home/behavior/BEHAVIOR-1K/my_franka
PY="$HOME/miniconda3/condabin/conda run --no-capture-output -n behavior"
L=/home/behavior/ext/logs/cfg_sweep.log; R=/home/behavior/ext/runs/franka_choice
while systemctl --user is-active -q e1v2 || systemctl --user is-active -q stageb; do sleep 300; done
CK=data/train/choice_boxtf/checkpoints/last/pretrained_model
[ -f $CK/model.safetensors ] || { echo "no boxtf model, stop" >> $L; exit 1; }
for w in 0.5 1.5 2 3; do
  OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES $PY python ../steering/franka_steer/eval_choice.py --ckpt $CK --annot box \
    --scenes 20 --cfg-w $w --out $R/eval_boxtf_cfg$w.json >> $L 2>&1
  echo "$(date '+%F %T') w=$w $(grep -o '"steer_acc": [0-9.]*' $R/eval_boxtf_cfg$w.json | head -1)" >> $L
done
echo "$(date '+%F %T') done" >> $L
