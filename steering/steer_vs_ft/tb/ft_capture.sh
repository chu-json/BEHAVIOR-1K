#!/usr/bin/env bash
# FT stage 1: capture perturbed initial scenes as a TAMPER env package (zero actions, 2 s episodes).
# Usage: ft_capture.sh NAME PERTURB EPISODES [PORT]   -> $TB/spec/NAME/{tamper,capture_eval,capture.log}
# Uses its own queue port (default 8011) and no policy server, so it can run beside an eval queue.
set -u
NAME=$1; PERTURB=$2; EPS=$3; PORT=${4:-8011}
TB=/home/behavior/ext/toyblocks; REPO=$TB/repo; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb
OUT=$TB/spec/$NAME; mkdir -p $OUT; L=$OUT/capture.log
export OMNI_KIT_ACCEPT_EULA=YES PATH=$REPO/.venv/bin:$PATH; cd $REPO
python $H/steer_queue.py --dataset-path $TB/data/toyblocks-data/Easy/Val/Easy_Val_1k --episode-indices "$EPS" \
  --perturb "$PERTURB" --perturb-seed 1 --port $PORT --log-level WARNING >> $L 2>&1 &
QP=$!; trap "kill $QP 2>/dev/null" EXIT
for i in $(seq 60); do curl -s localhost:$PORT/size >/dev/null && break; sleep 2; done
echo "$(date '+%F %T') queue size $(curl -s localhost:$PORT/size)" >> $L
python scripts/evaluate.py --task tbspec_src-v0 --queue_url http://localhost:$PORT/next \
  --obs_mode rgb --enable_cameras --num_envs ${NUM_ENVS:-8} --env-cfg.episode-length-s 2.0 \
  --tamper_output_dir $OUT/tamper --output_dir $OUT/capture_eval --headless >> $L 2>&1
echo "$(date '+%F %T') capture exit $?" >> $L
