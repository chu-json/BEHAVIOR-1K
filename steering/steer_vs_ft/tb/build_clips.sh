#!/usr/bin/env bash
# Regenerate every report clip (task + live language-input overlay) into report/clips/clips_main.json.
set -u
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft; PY=/home/behavior/ext/toyblocks/repo/.venv/bin/python
S=()
add() { S+=("$1:$2:$3:$4"); }
for e in 0 1 2 3 4 5 6 7 8 9; do sc="Neighbour clutter 5 mm (scene $e)"
  add vid_adj_none $e "$sc" "Frozen policy, steering off"; add vid_adj_adapt $e "$sc" "Frozen + risk-gated guidance"
  add vid_adj_ftmix $e "$sc" "FT-Mix (fine-tuned, steering off)"; add vid_adj_ftclean $e "$sc" "FT-Clean (fine-tuned, steering off)"
  add vid_adj_ftadj16k $e "$sc" "FT-Adjacent 16k (specialist, steering off)"
done
for e in 1 3 9; do sc="Neighbour clutter 5 mm (scene $e)"
  add vid_adj_gmode $e "$sc" "Frozen + grasp-mode guidance"; add vid_adj_guide $e "$sc" "Frozen + always-on guidance"
  add vid_adj_bon $e "$sc" "Best-of-8 (baseline, not steering)"
done
for e in 0 1 4 8 10 12 14 15; do sc="Tower of 3 beside the path (scene $e)"
  add vid_tow3_none $e "$sc" "Frozen policy, steering off"; add vid_tow3_adapt $e "$sc" "Frozen + risk-gated guidance"
  t=$([ $e -lt 8 ] && echo a || echo b)
  add vid_tow3${t}_ftmix $e "$sc" "FT-Mix (fine-tuned, steering off)"; add vid_tow3${t}_ftclean $e "$sc" "FT-Clean (fine-tuned, steering off)"
  add vid_tow3${t}_ftadj16k $e "$sc" "FT-Adjacent 16k (specialist, steering off)"
done
for e in 0 12 15; do add vid_tow3_bon $e "Tower of 3 beside the path (scene $e)" "Best-of-8 (baseline, not steering)"; done
for e in 0 1 2 3 4; do sc="Clean scene, no perturbation (scene $e)"
  add vid_clean_none $e "$sc" "Frozen policy, steering off"; add vid_clean_adapt $e "$sc" "Frozen + risk-gated guidance"
  add vid_clean_ftmix $e "$sc" "FT-Mix (fine-tuned, steering off)"; add vid_clean_ftclean $e "$sc" "FT-Clean (fine-tuned, steering off)"
  add vid_clean_ftadj16k $e "$sc" "FT-Adjacent 16k (specialist, steering off)"
done
for e in 0 4 6; do sc="Target moved 14 cm toward the base (scene $e)"
  add vid_reach14_none $e "$sc" "Frozen policy, steering off"; add vid_reach14_adapt $e "$sc" "Frozen + risk-gated guidance"
  add vid_reach14_ftmix $e "$sc" "FT-Mix (fine-tuned, steering off)"; add vid_reach14_ftclean $e "$sc" "FT-Clean (fine-tuned, steering off)"
  add vid_reach14_ftadj16k $e "$sc" "FT-Adjacent 16k (specialist, steering off)"
done
# scenes picked BECAUSE outcomes differ (see queue_vid2.sh): both frozen runs solved the first pick + place, both 16k runs failed; 62 is the reverse
for e in 7 13 16 45 51 62; do sc="Target moved 14 cm toward the base (scene $e)"
  add vid_reach14b_none $e "$sc" "Frozen policy, steering off"; add vid_reach14b_adapt $e "$sc" "Frozen + risk-gated guidance"
  add vid_reach14b_ftadj16k $e "$sc" "FT-Adjacent 16k (specialist, steering off)"
done
for e in 1 2; do add vid_ontop_none $e "Block placed on the target, movable (scene $e)" "Frozen policy, steering off"; done
# ONLY=ftadj16k JSON=clips_ftadj16k.json build_clips.sh  -> build just the matching runs into their own metadata file
if [ -n "${ONLY:-}" ]; then K=(); for s in "${S[@]}"; do [[ "${s%%:*}" == *"$ONLY"* ]] && K+=("$s"); done; S=("${K[@]}"); fi
CLIPS_JSON=${JSON:-clips_main.json} $PY $H/tb/make_clips.py $H/report/clips "${S[@]}"
