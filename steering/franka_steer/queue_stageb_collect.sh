#!/usr/bin/env bash
# 2026-12-08: Stage B (apple specialist, dense scenes) collection in parallel with the e1v2 Stage A collection (both
# CPU-bound sims). Stops starting new chunks once e1v2 has finished collecting (its training needs the CPUs).
set -u
cd /home/behavior/BEHAVIOR-1K/my_franka
L=/home/behavior/ext/logs/stageb_collect.log
D=/home/behavior/ext/data/franka_choice/stageb_apple
for c in 100 101 102 103 104; do
  if grep -aq "chunk 9 done" /home/behavior/ext/logs/e1v2.log; then echo "$(date '+%F %T') e1v2 collection done, stop" >> $L; break; fi
  OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES nice -n 5 ~/miniconda3/condabin/conda run --no-capture-output -n behavior \
    python ../steering/franka_steer/collect_stageb.py --episodes 200 --out $D --seed $c >> $L 2>&1
  echo "$(date '+%F %T') stageb chunk $c done: $(ls $D | wc -l) demos" >> $L
done
echo "$(date '+%F %T') done" >> $L
