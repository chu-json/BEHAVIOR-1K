#!/usr/bin/env bash
# One ToyBlocks eval condition through the (copied) official pipeline, optionally with steering + perturbation.
# Usage: run_eval.sh NAME EPISODES [PERTURB] [STEER_MODE] [-- extra launch_eval args]
#   PERTURB: none | tower:H | adjacent:G | ontop        (tb/steer_queue.py)
#   STEER_MODE: official (unmodified server+client) | none | guide | trajopt | guide+trajopt
#   PERMISSION=movable|protected env var (protected: perturbation blocks hidden from the oracle planner).
#   MODEL_PATH=<ckpt.safetensors> evaluates another checkpoint (fine-tuned arms); default = released model.
#   Extra steering flags: STEER_EXTRA="--steer.guide-scale 2 ..." env var.
# Results: /home/behavior/ext/toyblocks/runs/NAME/ (pipeline run dir + steer.jsonl + launch.log)
set -euo pipefail
NAME=$1; EPS=$2; PERTURB=${3:-none}; MODE=${4:-official}; shift $(( $# < 4 ? $# : 4 ))
[ "${1:-}" = "--" ] && shift
TB=/home/behavior/ext/toyblocks; REPO=$TB/repo; HERE=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb
DATA=${DATASET:-$TB/data/toyblocks-data/Easy/Val/Easy_Val_1k}  # DATASET=<path>: another ToyBlocks split
OUT=$TB/runs/$NAME; mkdir -p "$OUT"
export OMNI_KIT_ACCEPT_EULA=YES PATH=$REPO/.venv/bin:$PATH
cd "$REPO"
if [ "$PERTURB" != none ]; then
  # eval task slots must match exactly the episodes the perturbed queue can serve -> pass that explicit list
  python $HERE/steer_queue.py --dataset-path $DATA --episode-indices "$EPS" \
    --perturb "$PERTURB" --permission ${PERMISSION:-movable} --dry --dump "$OUT/served.jsonl" --log-level ERROR >/dev/null 2>&1
  EPS=$(python -c "import json,sys; print(','.join(str(json.loads(l)['episode_index']) for l in open(sys.argv[1])))" "$OUT/served.jsonl")
  [ -z "$EPS" ] && { echo "$(date '+%F %T') no servable episodes; exit 3" >> "$OUT/launch.log"; exit 0; }
fi
CMD=$(python scripts/launch_eval.py --policy maniflow \
  --model-path ${MODEL_PATH:-$TB/models/maniflow-tb/checkpoints/steps_200000_model.safetensors} \
  --dataset-path $DATA --episode-indices "$EPS" \
  --num-envs ${NUM_ENVS:-10} --expert-timeout-scale ${TIMEOUT_SCALE:-3.0} --no-save-lerobot "$@" --dry-run 2>/dev/null | tail -1)
CMD=${CMD/$REPO\/scripts\/eval\/run_eval_pipeline.sh/$HERE\/run_eval_pipeline_steer.sh}
ENVV="RUNS_ROOT=$OUT"
if [ "$PERTURB" != none ]; then
  # perturbed setups always need the patched client (oracle reads the rewritten HL state; recording gate off)
  ENVV="$ENVV STEER_QUEUE_PY=$HERE/steer_queue.py STEER_QUEUE_ARGS='--perturb $PERTURB --permission ${PERMISSION:-movable}' STEER_EVAL_PY=$HERE/eval_steer.py STEER_ABSTAIN_LOG=$OUT/abstain.jsonl STEER_EXEC_LOG=$OUT/exec.jsonl"
fi
if [ "$MODE" != official ]; then
  ENVV="$ENVV STEER_EXEC_LOG=$OUT/exec.jsonl"  # executed-state checker log (diagnostic only)
  ENVV="$ENVV STEER_SERVER_PY=$HERE/steer_server.py STEER_SERVER_ARGS='--steer.mode $MODE --steer.log $OUT/steer.jsonl ${STEER_EXTRA:-}' STEER_EVAL_PY=$HERE/eval_steer.py"
fi
echo "$(date '+%F %T') $NAME eps=$EPS perturb=$PERTURB mode=$MODE" | tee -a "$OUT/launch.log"
echo "env $ENVV ${CMD#env }" > "$OUT/cmd.sh"; [ -n "${DRYCHECK:-}" ] && { cat "$OUT/cmd.sh"; exit 0; }
set +e; ( eval "env $ENVV ${CMD#env }" ) >> "$OUT/launch.log" 2>&1
echo "$(date '+%F %T') exit $?" >> "$OUT/launch.log"
