#!/usr/bin/env bash
# Crash-safe rest of the BEHAVIOR forgetting test (steering/queue_forget.sh). The PC crashed at 14:10 on 2026-12-11
# during pt50 shoes (12/20 done). Each (model, task) run only does the (instance, seed) pairs missing from its
# rollouts.csv (rollout files are named <task>_<instance>_<seed> and each rollout reseeds itself, so a resumed run gives
# the same pairs as an uninterrupted one). Safe to rerun any number of times, e.g. from a unit started at boot.
# Pairs: rollout i = (instance i % 10, seed i), i = 0..19 for trash/shoes; radio: 2025 val instances, seeds 0..19.
# When everything is done, starts the Franka queue (franka-rest) once.
set -u
REPO=/home/behavior/BEHAVIOR-1K; EXT=/home/behavior/ext; LOGS=$EXT/logs; L=$LOGS/forget.log; R=$EXT/runs/forget
cd $REPO
log() { echo "$(date '+%F %T') $*" >> $L; }
PT50="$EXT/ckpt/openpi_comet/pi05-b1kpt50-cs32|pi05_b1k-pt50_cs32_bs64_lr2.5e-5_step50k"
SFT="$EXT/ckpt/pi05-turning_on_radio-sft|pi05_b1k-turning_on_radio_lr2.5e-6_step20k_sft"
declare -A TMAX=([turning_on_radio]=3000 [picking_up_trash]=7901 [putting_shoes_on_rack]=11589)
RADIO_VAL=$(cd $REPO && python3 -c "import ast,re;s=open('steering/run_rollouts.py').read();print(' '.join(map(str,ast.literal_eval(re.search(r'RADIO_2025_VAL\s*=\s*(\[[^\]]*\])',s).group(1)))))" 2>/dev/null)
touch $EXT/GPU_LOCK
SERVER=""
trap 'kill $SERVER 2>/dev/null; rm -f $EXT/GPU_LOCK' EXIT
log "forget-resume started"

serve() {  # "ckpt|config" task tag
  kill $SERVER 2>/dev/null; sleep 5
  local ck=${1%%|*} cf=${1#*|}
  (cd $EXT/openpi-comet && XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.32 \
    exec .venv/bin/python $REPO/steering/comet_server.py --ckpt $ck --config $cf --task $2 --port 8000) \
    > $LOGS/forget_server_$3.log 2>&1 &
  SERVER=$!
  for _ in $(seq 1 120); do curl -s -m 2 localhost:8000/healthz > /dev/null && return 0; sleep 5; done
  log "server $3 failed to start"; return 1
}
missing() {  # out-dir "inst0 inst1 ..." -> prints "INSTANCES|SEEDS" still to run (empty if done)
  python3 - "$1/rollouts.csv" "$2" <<'EOF'
import csv, os, sys
inst = sys.argv[2].split()
done = set()
if os.path.exists(sys.argv[1]) and os.path.getsize(sys.argv[1]) > 0:
    done = {(r["instance_id"], r["seed"]) for r in csv.DictReader(open(sys.argv[1]))}
todo = [(inst[i % len(inst)], str(i)) for i in range(20) if (inst[i % len(inst)], str(i)) not in done]
if todo:
    print(" ".join(t[0] for t in todo) + "|" + " ".join(t[1] for t in todo))
EOF
}
run() {  # spec task tag instances
  local spec=$1 t=$2 tag=$3 out=$R/$3 todo
  todo=$(missing $out "$4")
  [ -z "$todo" ] && return 0
  log "$tag: $(echo ${todo#*|} | wc -w) rollouts to go"
  serve "$spec" $t $tag || return 1
  OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES ~/miniconda3/condabin/conda run --no-capture-output -n behavior \
    python steering/run_rollouts.py --task $t --max-steps ${TMAX[$t]} --resolution full --base-mass default \
    --full-scene --output-dir $out --instances ${todo%|*} --seeds ${todo#*|} >> $out.log 2>&1
  log "$tag: $(python3 steering/analyze_forget.py $out $out 2>/dev/null | sed -n 3p | sed 's/^ *//')"
}

I10="0 1 2 3 4 5 6 7 8 9"
for t in picking_up_trash putting_shoes_on_rack; do
  run "$PT50" $t pt50_$t "$I10"; run "$SFT" $t sft_$t "$I10"
done
[ -n "$RADIO_VAL" ] || { log "could not read RADIO_2025_VAL"; exit 1; }
run "$PT50" turning_on_radio pt50_radio "$RADIO_VAL"; run "$SFT" turning_on_radio sft_radio "$RADIO_VAL"
kill $SERVER 2>/dev/null; SERVER=""

ok=1
for d in pt50_picking_up_trash sft_picking_up_trash pt50_putting_shoes_on_rack sft_putting_shoes_on_rack; do
  [ -z "$(missing $R/$d "$I10")" ] || ok=0
done
for d in pt50_radio sft_radio; do [ -z "$(missing $R/$d "$RADIO_VAL")" ] || ok=0; done
[ $ok = 1 ] || { log "forget-resume: some runs still incomplete (see above); not starting franka-rest"; exit 1; }
log "BEHAVIOR forgetting test done"
rm -f $EXT/GPU_LOCK
if [ ! -e $LOGS/franka_rest.started ]; then
  touch $LOGS/franka_rest.started
  systemd-run --user --unit=franka-rest --collect /home/behavior/ext/logs/franka_rest.sh
  log "started franka-rest"
fi
