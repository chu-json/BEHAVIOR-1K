#!/usr/bin/env bash
# FT data for one family: capture (TAMPER) -> expert demos for N seeds -> RGB-only merge.
# Usage: ft_family.sh NAME PERTURB EPISODES NSEEDS PORT    -> $TB/spec/NAME/merged_rgb
set -u
NAME=$1; PERTURB=$2; EPS=$3; NSEEDS=$4; PORT=$5
TB=/home/behavior/ext/toyblocks; REPO=$TB/repo; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; OUT=$TB/spec/$NAME
mkdir -p $OUT; L=$OUT/family.log; log() { echo "$(date '+%F %T') $*" >> $L; }
export OMNI_KIT_ACCEPT_EULA=YES PATH=$REPO/.venv/bin:$PATH
if [ -f $OUT/tamper/tamper_summary.json ]; then log "reusing capture"; else
  log "capture $PERTURB eps=$EPS"; NUM_ENVS=8 $H/ft_capture.sh $NAME $PERTURB "$EPS" $PORT; fi
log "captured $(python3 -c "import json;print(json.load(open('$OUT/tamper/tamper_summary.json'))['num_captured'])" 2>/dev/null)"
for s in $(seq 0 $((NSEEDS-1))); do
  if [ -f $OUT/datasets_s$s/problem_unknown_problem/.execution_complete ]; then log "seed $s already complete; skip"; continue; fi
  log "expert seed $s"
  $H/ft_expert.sh $NAME $s --skip-merge --data-dir $OUT/datasets_s$s
  log "seed $s successes: $(find $OUT/datasets_s$s -path '*blocks_success*' -name 'episode_*.parquet' 2>/dev/null | wc -l) parquet / dirs $(ls -d $OUT/datasets_s$s/*/blocks_success 2>/dev/null | wc -l)"
done
cd $REPO; log "merge"
python scripts/datagen/merge_datasets.py --input_dirs $(ls -d $OUT/datasets_s? 2>/dev/null) --output_dir $OUT/merged_rgb \
  --cameras observation.images.camera:front_camera observation.images.camera:gripper_camera --num_workers 6 >> $L 2>&1
N=$(python3 -c "import json;print(json.load(open('$OUT/merged_rgb/meta/info.json'))['total_episodes'])" 2>/dev/null || echo 0)
V=$(python3 -c "import json;print(sum(v.get('dtype')=='video' for v in json.load(open('$OUT/merged_rgb/meta/info.json'))['features'].values()))" 2>/dev/null || echo 0)
log "merged episodes: $N, video keys: $V"
[ "$N" -gt 0 ] && [ "$V" -eq 2 ] && touch $OUT/DONE || { log "FAILED: merged episodes=$N video keys=$V (need >0 and 2)"; exit 1; }
