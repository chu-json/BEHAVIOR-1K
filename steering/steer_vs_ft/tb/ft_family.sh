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
  log "expert seed $s"
  $H/ft_expert.sh $NAME $s --skip-merge --data-dir $OUT/datasets_s$s
  log "seed $s successes: $(find $OUT/datasets_s$s -path '*blocks_success*' -name 'episode_*.parquet' 2>/dev/null | wc -l) parquet / dirs $(ls -d $OUT/datasets_s$s/*/blocks_success 2>/dev/null | wc -l)"
done
cd $REPO; log "merge"
python scripts/datagen/merge_datasets.py --input_dirs $(ls -d $OUT/datasets_s*) --output_dir $OUT/merged_rgb \
  --cameras front_camera gripper_camera --num_workers 6 >> $L 2>&1
log "merged: $(grep -E 'Episodes:|Frames:' $L | tail -2 | tr '\n' ' ')"; touch $OUT/DONE
