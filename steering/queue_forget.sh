#!/usr/bin/env bash
# Forgetting test on a released fine-tune (user request 2026-12-10). Comet's radio SFT = Comet's 50-task pi0.5 (pt50)
# fine-tuned 20k steps on turning_on_radio only (openpi-comet config pi05_b1k-turning_on_radio_lr2.5e-6_step20k_sft
# loads sunshk/openpi_comet/pi05-b1kpt50-cs32). Question: on tasks pt50 was trained on, does the radio SFT lose what
# pt50 could do? Our own ft_cont2 is not tested: its lineage (pi05_base -> released radio ckpt -> ft) never saw
# another R1Pro task, so there is nothing to forget.
#
# 1. waits for the Franka e1v2 queue to finish its style tests (eval_box_as_tint), then stops it before boxtf training
#    (stageb / cfg-sweep units were stopped by hand beforehand; they only wait on e1v2)
# 2. screen: pt50 on 4 short tasks, 2 rollouts each -> keep the 2 tasks with the highest mean Q score
# 3. main: pt50 and radio SFT, 20 paired rollouts each (instances 0-9 x 2 seeds), on the 2 tasks + the radio
#    (radio: 2025 val instances, 3000 steps, same protocol as the earlier Comet radio runs)
# 4. resumes the Franka queue: boxtf training + evals, then stageb.sh, then cfg_sweep.sh (unit franka-rest)
# Protocol: whole house, robot's own base mass, full-res cameras, timeout = 1.5 x mean human demo (official default).
set -u
REPO=/home/behavior/BEHAVIOR-1K; EXT=/home/behavior/ext; LOGS=$EXT/logs; L=$LOGS/forget.log; R=$EXT/runs/forget
mkdir -p $R; cd $REPO
log() { echo "$(date '+%F %T') $*" >> $L; }
PT50="$EXT/ckpt/openpi_comet/pi05-b1kpt50-cs32|pi05_b1k-pt50_cs32_bs64_lr2.5e-5_step50k"
SFT="$EXT/ckpt/pi05-turning_on_radio-sft|pi05_b1k-turning_on_radio_lr2.5e-6_step20k_sft"
declare -A TMAX=([turning_on_radio]=3000 [picking_up_trash]=7901 [putting_shoes_on_rack]=11589
                 [hiding_Easter_eggs]=11429 [setting_mousetraps]=15294)

# ---- 1. pause the Franka queue at the boundary between its tests and the next training run
while systemctl --user is-active -q e1v2 && ! grep -q "eval eval_box_as_tint" $LOGS/e1v2.log; do sleep 120; done
systemctl --user stop e1v2 2>/dev/null
log "Franka e1v2 stopped after its style tests (boxtf training deferred to franka-rest)"
touch $EXT/GPU_LOCK

SERVER=""
trap 'kill $SERVER 2>/dev/null; rm -f $EXT/GPU_LOCK' EXIT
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
roll() {  # task out extra-args...
  local t=$1 out=$2; shift 2
  OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES ~/miniconda3/condabin/conda run --no-capture-output -n behavior \
    python steering/run_rollouts.py --task $t --max-steps ${TMAX[$t]} --resolution full --base-mass default \
    --full-scene --output-dir $out "$@" > $out.log 2>&1
  log "$(basename $out): $(python3 - $out/rollouts.csv <<'EOF'
import csv, sys
try:
    rows = list(csv.DictReader(open(sys.argv[1])))
    q = [float(r["q_score"] or 0) for r in rows]
    print(f"{len(rows)} rollouts, success {sum(r['success'] == 'True' for r in rows)}, mean Q {sum(q) / max(len(q), 1):.3f}")
except Exception as e:
    print(f"no results ({e})")
EOF
)"
}

# ---- 2. screen pt50 on short tasks
for t in picking_up_trash putting_shoes_on_rack hiding_Easter_eggs setting_mousetraps; do
  serve "$PT50" $t pt50_$t && roll $t $R/screen_pt50_$t --instances 0 1 --seeds 0 0
done
TASKS=$(python3 - $R <<'EOF'
import csv, glob, os, sys
m = {}
for f in glob.glob(os.path.join(sys.argv[1], "screen_pt50_*/rollouts.csv")):
    q = [float(r["q_score"] or 0) for r in csv.DictReader(open(f))]
    m[f.split("screen_pt50_")[1].split("/")[0]] = sum(q) / max(len(q), 1)
order = ["picking_up_trash", "putting_shoes_on_rack", "hiding_Easter_eggs", "setting_mousetraps"]  # short first
print(" ".join(sorted(m, key=lambda t: (-m[t], order.index(t)))[:2]))
EOF
)
log "screen done; main tasks: $TASKS"

# ---- 3. paired main runs: 20 rollouts per model per task, same (instance, seed) pairs
for t in $TASKS; do
  for mt in pt50:$PT50 sft:$SFT; do
    tag=${mt%%:*}; spec=${mt#*:}
    serve "$spec" $t ${tag}_$t && roll $t $R/${tag}_$t --instances 0 1 2 3 4 5 6 7 8 9 -n 20 --base-seed 0
  done
done
for mt in pt50:$PT50 sft:$SFT; do  # radio: 2025 val instances (run_rollouts default), seeds 0-19
  tag=${mt%%:*}; spec=${mt#*:}
  serve "$spec" turning_on_radio ${tag}_radio && roll turning_on_radio $R/${tag}_radio -n 20 --base-seed 0
done
kill $SERVER 2>/dev/null; SERVER=""
log "BEHAVIOR forgetting test done"

# ---- 4. resume the Franka queue
rm -f $EXT/GPU_LOCK
systemd-run --user --unit=franka-rest --collect /home/behavior/ext/logs/franka_rest.sh
log "started franka-rest"
