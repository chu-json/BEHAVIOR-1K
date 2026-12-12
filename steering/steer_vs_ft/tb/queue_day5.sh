#!/usr/bin/env bash
# Day-5 queue: (1) goal-stratified screen of the frozen base policy on the official Easy Val smoke set (256 eps,
# all 100 goals; probe mode = frozen draw + K=8 support diagnostics); (2) continuous difficulty sweep, 2 frozen
# repeats per level (none + probe) + adaptive guidance + best-of-8 selection per level for the between/within-scene variance decomposition (IDEAS 3.1).
set -u
TB=/home/behavior/ext/toyblocks; H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; L=$TB/runs/queue_day5.log
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
until [ -f $TB/runs/queue_day4.DONE ] || ! systemctl --user is-active -q tb-day4; do sleep 120; done
rm -f /home/behavior/ext/GPU_LOCK
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done
touch /home/behavior/ext/GPU_LOCK
run() { log "start $*"; $H/run_eval.sh "$@"; log "done $1: $(tail -1 $TB/runs/$1/launch.log)"; }
run screen_smoke_probe "0-1,3,11,14,28,31,36-37,42,54,60,62-64,66,73,75,80,90-91,94,98,104,108,113,117,119,123,130,133,136,141,145,149-150,153,157,162,168,170-172,181,186,192,195-197,202,206,208,211,213,216,228,230,234,240,250,253,255-256,258,264,267,273,279,285,287,289,293-294,296-298,304,309-310,319,321,323-324,326,338,341,344,351,354,356,360-361,365-366,371,376-377,381,384-385,392,403,408-410,415,425,429-430,432-433,439,442,445-446,449,457-458,461,463,470,476,478,480-481,484-485,488,501,507,512-514,516,524,526-527,531,534,542,545,554-556,558,562-563,570,573,575,582-583,587,591,595,603,606,609,613,620-621,625-626,629,631,637,643-644,646,648,651,657,661,663-664,676-677,680,683,685,692,695,698-699,703-705,711,717,719,727,729,735,738,743,746,753,756,758-761,763,773,777,783,790,797,803-804,813,816,824,828-829,832,834,843-845,853,855,858,864,867,870-871,881,885,890,892,900,911-912,914-915,923,926,929,934-935,940,942,946,956,958,960-961,965,971,976,980,984,988,990-991" none probe
for g in 0.002 0.01 0.02 0.04; do
  run sw_adj${g#0.}_none 0-119 adjacent:$g none
  run sw_adj${g#0.}_probe 0-119 adjacent:$g probe
  run sw_adj${g#0.}_adapt 0-119 adjacent:$g adaptive
  run sw_adj${g#0.}_bon 0-119 adjacent:$g bon
done
for h in 1 3; do
  run sw_tow${h}_none 0-239 tower:$h none
  run sw_tow${h}_probe 0-239 tower:$h probe
  run sw_tow${h}_adapt 0-239 tower:$h adaptive
  run sw_tow${h}_bon 0-239 tower:$h bon
done
rm -f /home/behavior/ext/GPU_LOCK; log "queue_day5 done"; touch $TB/runs/queue_day5.DONE
