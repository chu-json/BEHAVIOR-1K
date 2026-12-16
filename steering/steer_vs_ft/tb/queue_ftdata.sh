#!/usr/bin/env bash
# FT data queue: two parallel Isaac streams (separate capture ports, 14 vecgen envs each). Scenes from Val 200-999
# (disjoint from the eval scenes 0-119), perturb seed 1.
H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb; S=/home/behavior/ext/toyblocks/spec
eps() { python3 -c "import json,sys;e=[json.loads(l)['episode_index'] for l in open(sys.argv[1])];print(','.join(map(str,e[:int(sys.argv[2])])))" $1 $2; }
( $H/ft_family.sh ft_reach14 reach:0.14 "$(eps $S/reach14_served.jsonl 999)" 2 8012
  $H/ft_family.sh ft_tow3 tower:3 "$(eps $S/served_tower_3.jsonl 999)" 4 8012 ) &
( $H/ft_family.sh ft_adj5 adjacent:0.005 "$(eps $S/served_adjacent_0.005.jsonl 999)" 2 8013
  $H/ft_family.sh ft_clean none "$(eps $S/served_none.jsonl 250)" 1 8013 ) &
wait; touch $S/FTDATA.DONE
