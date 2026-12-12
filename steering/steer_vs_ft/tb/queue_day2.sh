#!/usr/bin/env bash
# Day-2 GPU queue (steer_vs_ft): steering vs frozen on the perturbation families + permission rung.
# Starts after queue_day1.DONE; aborts if the clean baseline gate is not met (a broken baseline makes
# every steering number meaningless). Log: runs/queue_day2.log
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; PY=$TB/repo/.venv/bin/python
L=$TB/runs/queue_day2.log; mkdir -p $TB/runs
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
log "waiting for queue_day1.DONE"
until [ -f $TB/runs/queue_day1.DONE ]; do sleep 120; done
G=$($PY $H/analyze.py gateA_official 2>/dev/null | head -1); log "gate: $G"
K=$(echo "$G" | sed -n 's/.*success \([0-9]*\)\/.*/\1/p')
if [ -z "$K" ] || [ "$K" -lt 20 ]; then log "ABORT: clean gate not met (need >=20/30 to proceed unattended; proposal gate 24/30)"; exit 1; fi
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
# does steering cost anything on clean scenes? (retention-style check for the steering arm)
run clean_guide 0-29 none guide
# adjacent: top up the frozen baseline to >=20 valid episodes, then steering arms over the same episodes
run p_adj005_none_b 30-49 adjacent:0.005 none
run p_adj005_guide 0-49 adjacent:0.005 guide
run p_adj005_gt 0-49 adjacent:0.005 guide+trajopt
# tower (transport path blocked by a 2-high distractor stack)
run p_tower2_guide 0-119 tower:2 guide
run p_tower2_gt 0-119 tower:2 guide+trajopt
# permission rung: identical ontop layouts, blocker protected -> correct response is abstain (abstain.jsonl);
# we still execute the permission-blind plan to measure what not abstaining costs
export PERMISSION=protected; run p_ontop_prot 0-29 ontop none; unset PERMISSION
run clean_gt 0-29 none guide+trajopt
rm -f /home/behavior/ext/GPU_LOCK
log "queue_day2 done"
touch $TB/runs/queue_day2.DONE
