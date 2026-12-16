#!/usr/bin/env bash
# FT stage 2: expert demos (FF + cuRobo, vecgen --init-from-scene) from a captured TAMPER dir, + annotate + merge.
# Usage: ft_expert.sh NAME [SEED] [extra run_tamper_pipeline args]  -> $TB/spec/NAME/tamper/{datasets,merged}
set -u
NAME=$1; SEED=${2:-0}; shift $(( $# < 2 ? $# : 2 ))
TB=/home/behavior/ext/toyblocks; REPO=$TB/repo; OUT=$TB/spec/$NAME
export OMNI_KIT_ACCEPT_EULA=YES PATH=$REPO/.venv/bin:$PATH; cd $REPO
echo "$(date '+%F %T') expert start seed=$SEED" >> $OUT/expert.log
python scripts/datagen/run_tamper_pipeline.py --tamper-dir $OUT/tamper --exec-num-envs ${EXEC_ENVS:-14} \
  --record-videos --seed $SEED --annotate-workers 6 --merge-workers 6 "$@" >> $OUT/expert.log 2>&1
echo "$(date '+%F %T') expert exit $?" >> $OUT/expert.log
