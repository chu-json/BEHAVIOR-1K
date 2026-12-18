#!/usr/bin/env bash
# Specialist FT (2026-12-16 user direction): FT-Adjacent-only = audited 5 mm adjacent expert demos only (no clean replay,
# no other family), from the released checkpoint, same recipe as ftmix/ftclean (lr 3e-5, warmup 200, dbs 16) but run
# to 16k steps with a checkpoint every 2k so budgets can be matched by optimizer steps (8k = ftmix/ftclean) and by
# adjacent-sample exposure / epochs (see ft_budget.py). Strictly serial on the GPU (two Isaac streams OOM'd).
# Evaluated on every family + clean, at intermediate checkpoints, and with adaptive steering on top (steerability).
set -u
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; TB=/home/behavior/ext/toyblocks; S=$TB/spec; L=$TB/runs/queue_ftadj.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
# GPU guard (Dec 16 17:59 the GPU fell off the bus; every later step "finished" in seconds with no episodes)
gpu() { nvidia-smi -L >/dev/null 2>&1 || { log "ABORT: GPU not available (nvidia-smi failed)"; exit 2; }; }
chk() { [ -n "$(find $TB/runs/$1 -name eval_episodes.json 2>/dev/null | head -1)" ] || { log "ABORT: $1 produced no episodes"; gpu; exit 3; }; }
ev() { gpu; [ -n "$(find $TB/runs/$1 -name eval_episodes.json 2>/dev/null | head -1)" ] && { log "skip $1 (exists)"; return; }
       log "start $1"; MODEL_PATH=$CK $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; chk $1; }
fz() { CK=$TB/models/maniflow-tb/checkpoints/steps_200000_model.safetensors ev "$@"; }
ck() { ls $(ls -td $TB/runs_ft/$1-* | head -1)/checkpoints/steps_$2_model.safetensors 2>/dev/null; }
allfam() {  # $1 = run prefix, $2 = rep suffix
  ev $1_adj5_none$2 0-119 adjacent:0.005 none
  ev $1_clean_none$2 0-59 none none
  ev $1_reach14_none$2 0-119 reach:0.14 none
  ev $1_tow3_none$2 0-119 tower:3 none
  ev $1_tow3x_none$2 120-209 tower:3 none
}
log "queue_ftadj start"
gpu
[ -n "$(ck ftadj 16000)" ] || SAVE_INT=2000 $H/ft_train.sh ftadj 16000 16 3e-5 200 $S/ft_adj5/merged_rgb
[ -n "$(ck ftadj 16000)" ] || { log "ABORT: ftadj training produced no 16k checkpoint"; gpu; exit 4; }
# 1. frozen fills so clean retention and tower 120-209 have >=20 paired scenes (clean frozen had only 10)
fz fz_clean_none 0-59 none none; fz fz_clean_none_r2 0-59 none none
fz fz_tow3x_none 120-209 tower:3 none; fz fz_tow3x_none_r2 120-209 tower:3 none
# 2. FT-Adj at the matched step budget (8k), all families, 2 reps
CK=$(ck ftadj 8000); [ -f "$CK" ] || { log "no ftadj 8k ckpt"; exit 1; }
allfam ftadj8k ""; allfam ftadj8k _r2
# 3. steering on the fine-tuned checkpoints (does specialisation change responsiveness to steering?)
ev ftadj8k_adj5_adapt 0-119 adjacent:0.005 adaptive
ev ftadj8k_tow3_adapt 0-119 tower:3 adaptive
ev ftadj8k_reach14_adapt 0-119 reach:0.14 adaptive
ev ftadj8k_adj5_adapt_r2 0-119 adjacent:0.005 adaptive
CK=$(ck ftmix 8000); ev ftmix_adj5_adapt 0-119 adjacent:0.005 adaptive; ev ftmix_tow3_adapt 0-119 tower:3 adaptive
# 4. training curve: FT-Adj at 2k / 4k / 16k, one rep, all families
for s in 2000 4000 16000; do CK=$(ck ftadj $s); [ -f "$CK" ] && allfam ftadj$((s/1000))k ""; done
CK=$(ck ftadj 16000); ev ftadj16k_adj5_adapt 0-119 adjacent:0.005 adaptive
# 5. ftmix / ftclean on the extra clean scenes 30-59 and ftmix 2k/4k curve
for arm in ftmix ftclean; do CK=$(ck $arm 8000); ev ${arm}_clean2_none 30-59 none none; done
for s in 2000 4000; do CK=$(ck ftmix $s); allfam ftmix$((s/1000))k ""; done
log "queue_ftadj done"; touch $TB/runs/queue_ftadj.DONE
