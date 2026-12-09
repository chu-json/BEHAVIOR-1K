#!/usr/bin/env bash
# 2026-12-08: E1 v2 - target-orientation leak fixed (collect_choice.py). smoke -> 10x200 collection -> box / none /
# box+text-frac 0.1 diffusion policies -> steerability evals (box, held-out, none, point & tint style shift).
set -u
cd /home/behavior/BEHAVIOR-1K/my_franka
PY="$HOME/miniconda3/condabin/conda run --no-capture-output -n behavior"
SIM="env OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES"
L=/home/behavior/ext/logs/e1v2.log
D=/home/behavior/ext/data/franka_choice; R=/home/behavior/ext/runs/franka_choice; mkdir -p $R
touch /home/behavior/ext/GPU_LOCK
rm -rf $D/smoke_v2
$SIM $PY python ../steering/franka_steer/collect_choice.py --episodes 20 --out $D/smoke_v2 --seed 998 >> $L 2>&1
n=$(ls $D/smoke_v2 | wc -l); echo "$(date '+%F %T') smoke v2: $n/20 demos" >> $L
[ "$n" -ge 8 ] || { echo "yield too low with random target yaw, stop" >> $L; rm -f /home/behavior/ext/GPU_LOCK; exit 1; }
for c in 0 1 2 3 4 5 6 7 8 9; do
  $SIM $PY python ../steering/franka_steer/collect_choice.py --episodes 200 --out $D/train --seed $c >> $L 2>&1
  echo "$(date '+%F %T') chunk $c done: $(ls $D/train | wc -l) demos" >> $L
done
train() {  # name annot text_frac
  $PY python ../steering/franka_steer/to_lerobot_choice.py --src $D/train --annot $2 --text-frac $3 --name choice_$1 >> $L 2>&1
  rm -rf data/train/choice_$1
  $PY lerobot-train --dataset.repo_id=local/choice_$1 --dataset.root=data/lerobot/choice_$1 --dataset.video_backend=pyav \
    --policy.type=diffusion --policy.push_to_hub=false --policy.device=cuda \
    --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 \
    --policy.crop_shape="[120,120]" --policy.down_dims="[256,512,1024]" \
    --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10 \
    --steps=40000 --batch_size=64 --log_freq=500 --save_freq=10000 --num_workers=8 \
    --output_dir=data/train/choice_$1 --wandb.enable=false > $R/train_$1.log 2>&1
  echo "$(date '+%F %T') trained $1" >> $L
}
ev() {  # ckpt-name annot out [--heldout]
  $SIM $PY python ../steering/franka_steer/eval_choice.py --ckpt data/train/choice_$1/checkpoints/last/pretrained_model \
    --annot $2 --scenes 20 ${4:-} --out $R/$3.json >> $L 2>&1
  echo "$(date '+%F %T') eval $3: $(grep -o '"steer_acc": [0-9.]*' $R/$3.json | head -1)" >> $L
}
train box box 0;   ev box box eval_box; ev box box eval_box_heldout --heldout
train none none 0; ev none none eval_none
ev box point eval_box_as_point; ev box tint eval_box_as_tint
train boxtf box 0.1; ev boxtf box eval_boxtf; ev boxtf none eval_boxtf_noannot
rm -f /home/behavior/ext/GPU_LOCK
echo "$(date '+%F %T') done" >> $L
