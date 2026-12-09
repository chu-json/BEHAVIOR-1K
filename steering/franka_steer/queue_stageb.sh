#!/usr/bin/env bash
# Two-stage forgetting experiment on the Franka (PLAN section 8). Runs after e1v2 (Stage A models); collects Stage B.
#   A        = choice_box (v2): follows a box to any object, 3-5 objects
#   Stage B  = apple specialist, 5-7 objects, box always on the apple (collect_stageb.py)
#   recipes  = fine-tune from A on B with Stage A replay 0 / 10 / 30 % of episodes; WiSE-FT blends of A and B0
# Stage B datasets use Stage A's normalisation stats (copied) so every model sees inputs scaled the same way.
# Evals (eval_choice.py): taskB  = dense apple scenes, box on the apple, 30 scenes   (specialist success)
#                         steerA = Stage A scenes, box on each object, 20 scenes      (retained steerability)
#                         confl  = dense apple scenes, box on each NON-apple object   (box vs specialist prior)
set -u
cd /home/behavior/BEHAVIOR-1K/my_franka
PY="$HOME/miniconda3/condabin/conda run --no-capture-output -n behavior"
SIM="env OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES"
L=/home/behavior/ext/logs/stageb.log
D=/home/behavior/ext/data/franka_choice; R=/home/behavior/ext/runs/franka_choice/stageb; mkdir -p $R
while systemctl --user is-active -q e1v2; do sleep 300; done
A=data/train/choice_box/checkpoints/last/pretrained_model
[ -f $A/model.safetensors ] || { echo "no Stage A model, stop" >> $L; exit 1; }
touch /home/behavior/ext/GPU_LOCK
# Stage B collection, sequential: two Isaac sims at once on this 12-core machine starve each other (2026-12-08)
for c in 100 101 102 103 104; do
  $SIM $PY python ../steering/franka_steer/collect_stageb.py --episodes 200 --out $D/stageb_apple --seed $c >> $L 2>&1
  echo "$(date '+%F %T') stageb chunk $c done: $(ls $D/stageb_apple | wc -l) demos" >> $L
done
nB=$(ls $D/stageb_apple | wc -l); echo "$(date '+%F %T') Stage B demos: $nB" >> $L
[ "$nB" -ge 200 ] || { echo "too few Stage B demos, stop" >> $L; exit 1; }
touch /home/behavior/ext/GPU_LOCK

mix() {  # name replay_fraction -> $D/mix_<name> with all Stage B episodes + r/(1-r) * nB random Stage A episodes
  local M=$D/mix_$1; rm -rf $M; mkdir -p $M
  ln -s $D/stageb_apple/ep_*.npz $M/
  python3 - "$D/train" "$M" "$2" "$nB" <<'PYEOF'
import glob, os, random, sys
src, dst, r, nb = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
eps = sorted(glob.glob(os.path.join(src, "ep_*.npz")))
k = min(len(eps), round(r / (1 - r) * nb)) if r > 0 else 0
for f in random.Random(0).sample(eps, k):
    os.symlink(f, os.path.join(dst, os.path.basename(f)))
print(f"mix {dst}: {nb} Stage B + {k} Stage A episodes")
PYEOF
}
finetune() {  # name
  $PY python ../steering/franka_steer/to_lerobot_choice.py --src $D/mix_$1 --annot box --name stageb_$1 >> $L 2>&1
  cp data/lerobot/choice_box/meta/stats.json data/lerobot/stageb_$1/meta/stats.json  # Stage A normalisation
  rm -rf data/train/stageb_$1
  $PY lerobot-train --policy.path=$A --policy.push_to_hub=false --policy.device=cuda \
    --dataset.repo_id=local/stageb_$1 --dataset.root=data/lerobot/stageb_$1 --dataset.video_backend=pyav \
    --steps=10000 --batch_size=64 --log_freq=500 --save_freq=5000 --num_workers=8 \
    --output_dir=data/train/stageb_$1 --wandb.enable=false > $R/train_$1.log 2>&1
  echo "$(date '+%F %T') fine-tuned $1: $(grep -ao 'loss:[0-9.]*' $R/train_$1.log | tail -1)" >> $L
}
evals() {  # tag ckpt
  $SIM $PY python ../steering/franka_steer/eval_choice.py --ckpt $2 --annot box --scene stageb --targets specialist \
    --scenes 30 --out $R/$1_taskB.json >> $L 2>&1
  $SIM $PY python ../steering/franka_steer/eval_choice.py --ckpt $2 --annot box --scenes 20 --out $R/$1_steerA.json >> $L 2>&1
  $SIM $PY python ../steering/franka_steer/eval_choice.py --ckpt $2 --annot box --scene stageb --scenes 20 \
    --out $R/$1_confl.json >> $L 2>&1
  echo "$(date '+%F %T') eval $1: taskB $(grep -o '"steer_acc": [0-9.]*' $R/$1_taskB.json | head -1)" \
       "steerA $(grep -o '"steer_acc": [0-9.]*' $R/$1_steerA.json | head -1)" \
       "confl $(grep -o '"steer_acc": [0-9.]*' $R/$1_confl.json | head -1)" >> $L
}

evals A $A
for name_r in r00:0 r10:0.1 r30:0.3; do
  n=${name_r%%:*}; r=${name_r#*:}
  mix $n $r >> $L 2>&1
  finetune $n
  evals $n data/train/stageb_$n/checkpoints/last/pretrained_model
done
for a in 0.25 0.5 0.75; do
  W=data/train/wise_r00_$a
  $PY python ../steering/franka_steer/wise_ft.py --a $A --b data/train/stageb_r00/checkpoints/last/pretrained_model \
    --alpha $a --out $W >> $L 2>&1
  evals wise$a $W
done
rm -f /home/behavior/ext/GPU_LOCK
echo "$(date '+%F %T') done" >> $L
