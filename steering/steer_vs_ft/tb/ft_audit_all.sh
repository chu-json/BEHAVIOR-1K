#!/usr/bin/env bash
# Dataset audit gate for the FT arms (2026-12-16). Waits for all four families' data, then:
#   ft_audit.py (knock replay with the eval rule, provenance, perturbation geometry, HL order) per merged root
#   ft_audit_init.py (initial scene vs Val, symbolic readout, final goal orientation vs Val)
#   ft_droplist.py (excluded problems + knocks + orientation flips) -> droplist.json + ft_filter.yaml
#   ft_inspect_batches.py on the exact ftmix / ftclean dataloaders (decoded RGB, state, heatmap, language, filter check)
# Signs off (spec/AUDIT_OK) only when every automatic check passes; otherwise writes spec/AUDIT_HOLD with reasons.
set -u
TB=/home/behavior/ext/toyblocks; S=$TB/spec; A=$S/audit; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb
REPO=$TB/repo; PY=$REPO/.venv/bin/python; L=$A/audit_all.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
FAMS="ft_reach14 ft_adj5 ft_tow3 ft_clean"
declare -A SERVED=([ft_reach14]=reach14_served.jsonl [ft_adj5]=served_adjacent_0.005.jsonl [ft_tow3]=served_tower_3.jsonl [ft_clean]=served_none.jsonl)
until [ -f $S/ft_reach14/DONE ] && [ -f $S/ft_adj5/DONE ] && [ -f $S/ft_tow3/DONE ] && [ -f $S/ft_clean/DONE ]; do sleep 300; done
log "all data DONE; auditing"
AUD=""; INI=""
for f in $FAMS; do
  $PY $H/ft_audit.py --family $f --roots $S/$f/merged_rgb --served $S/${SERVED[$f]} --out $A/$f.final.json > $A/$f.final.summary 2>>$L
  $PY $H/ft_audit_init.py --audit $A/$f.final.json --served $S/${SERVED[$f]} --out $A/init_$f.final.json > $A/init_$f.final.summary 2>>$L
  AUD="$AUD $A/$f.final.json"; INI="$INI $A/init_$f.final.json"
  log "$f: $(python3 -c "import json;d=json.load(open('$A/$f.final.json'))['summary'];print({k:d.get(k) for k in ['demos','demos_with_knock','unique_source_episodes','src_overlap_with_0_199','unknown_source','adj_gap_at_pick_mm']})")"
done
$PY $H/ft_droplist.py --audits $AUD --inits $INI --out $A/droplist.json > $A/droplist.summary 2>>$L
cat > $A/ft_filter.yaml <<EOF
type: ft_episode_filter.DropListedEpisodes
drop_list: $A/droplist.json
spatial_region: unused
apply_to_datasets: null
val_complements: []
EOF
log "droplist: $(tr -d '\n ' < $A/droplist.summary)"
# released stats into every root (what training uses), then inspect the exact dataloaders
for f in $FAMS; do r=$S/$f/merged_rgb; [ -f $r/meta/stats.recomputed.json ] || cp $r/meta/stats.json $r/meta/stats.recomputed.json; cp $TB/models/maniflow-tb/stats.json $r/meta/stats.json; done
export PYTHONPATH=$H LD_LIBRARY_PATH=$TB/ffmpeg7_libs:$REPO/.venv/lib/python3.11/site-packages/av.libs CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
for arm in ftmix ftclean; do
  if [ $arm = ftmix ]; then ROOTS="$S/ft_reach14/merged_rgb $S/ft_adj5/merged_rgb $S/ft_tow3/merged_rgb $S/ft_clean/merged_rgb"; else ROOTS="$S/ft_clean/merged_rgb"; fi
  (cd $REPO && $PY maniflow-tb/scripts/train_maniflow.py --num_gpus_per_node 1 --run_root_dir $TB/runs_ft --user_prefix inspect --data_root_dir $ROOTS \
    --pretrained_checkpoint $TB/models/maniflow-tb/checkpoints/steps_200000_model.safetensors --filter_config $A/ft_filter.yaml \
    --pause_on_attempt --filter_joint_jumps 0.5 --filter_small_rotates 10 --drop_redundant_table_moves --duration 8000 --dbs 16 \
    --num_workers 0 --dry_run 2>/dev/null | sed -n '/^Command:/,$p' | tail -n +2) > $A/inspect_cmd_$arm.sh
  (cd $REPO/maniflow-tb && timeout 1800 nice $PY $H/ft_inspect_batches.py --cmd $A/inspect_cmd_$arm.sh --out $A/inspect_$arm --batches 6) > $A/inspect_$arm.log 2>&1
  log "inspect $arm exit $?: $(grep -h 'DropListedEpisodes\] dropped' $A/inspect_$arm.log | head -1)"
done
# automatic checks
python3 - <<EOF > $A/checks.json
import json, re, glob
A = "$A"; fams = "$FAMS".split()
fail = []
dl = json.load(open(f"{A}/droplist.json"))
for f in fams:
    s = json.load(open(f"{A}/{f}.final.json"))["summary"]
    if s["src_overlap_with_0_199"]: fail.append(f"{f}: source overlap with eval ids {s['src_overlap_with_0_199']}")
    if s["unknown_source"]: fail.append(f"{f}: {s['unknown_source']} demos with unknown source")
    if s["knock_rate"] > 0.20: fail.append(f"{f}: knock rate {s['knock_rate']} > 0.20")
    kept = dl["report"][f]["kept"]
    if kept < 20: fail.append(f"{f}: only {kept} demos kept")
    info = json.load(open(f"/home/behavior/ext/toyblocks/spec/{f}/merged_rgb/meta/info.json"))
    nv = sum(v.get("dtype") == "video" for v in info["features"].values())
    if nv != 2: fail.append(f"{f}: {nv} video keys")
for arm in ["ftmix", "ftclean"]:
    try:
        rep = json.load(open(f"{A}/inspect_{arm}/inspect.json"))
    except Exception as e:
        fail.append(f"{arm}: inspection failed ({e})"); continue
    st = rep["tensor_stats(min,max,mean,std) over batches"]
    for cam in ["obs.front_rgb", "obs.gripper_rgb"]:
        if st.get(cam + "::per_sample_std_min", [0])[0] < 0.02: fail.append(f"{arm}: {cam} has near-blank samples")
    log = open(f"{A}/inspect_{arm}.log").read()
    m = re.findall(r"\[DropListedEpisodes\] dropped (\d+) .*?list has (\d+)", log)
    if not m: fail.append(f"{arm}: drop-list filter did not run")
    elif any(int(x) != int(y) for x, y in m): fail.append(f"{arm}: filter dropped != listed {m}")
print(json.dumps({"fail": fail}, indent=1))
EOF
if python3 -c "import json,sys;sys.exit(1 if json.load(open('$A/checks.json'))['fail'] else 0)"; then
  log "all checks pass -> AUDIT_OK"; cp $A/checks.json $S/AUDIT_OK
else
  log "checks FAILED -> AUDIT_HOLD: $(tr -d '\n' < $A/checks.json)"; cp $A/checks.json $S/AUDIT_HOLD
fi
