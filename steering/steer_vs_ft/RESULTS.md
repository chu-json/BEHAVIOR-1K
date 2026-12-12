# RESULTS

Quantitative results only, newest first. Every row: condition, n (paired units), metric, CI / test, artifact path.

| Date | Experiment | Condition | n | Result | Artifacts |
|---|---|---|---|---|---|
| 2026-12-11 | FK check | tb/fk.py vs recorded link poses (Easy val) | 40 frames | max pos err 3.8e-6 m | — |
| 2026-12-12 | Gate A: clean Easy Val 0-29, official server+client, oracle HL, 3x timeout | success 24/30 = 0.80 [0.63,0.90] (gate >= 24/30: PASS); collision 5/30; pick 69/70, place 63/69; 16 min wall, 10 envs | runs/gateA_official |
| 2026-12-12 | Frozen (our stack, steering off) clean Val 0-29 | 19/30 = 0.63 [0.46,0.78]; collision 6/30; 5 no-collision timeouts | runs/gateA_none |
| 2026-12-12 | Frozen, ontop (blocker on target; oracle relocates it first) | 13/30 = 0.43 [0.27,0.61]; collision 14/30; vs clean +6/-12 p=0.24 | runs/p_ontop_none |
| 2026-12-12 | Frozen, adjacent 5 mm neighbour | 8/22 = 0.36 [0.20,0.57]; collision 11/22; pick 17/31; vs clean +2/-8 p=0.11 | runs/p_adj005_none |
| 2026-12-12 | Checker predicted penetration (min_clear<0) per call*env | clean 1.3%, ontop 2.3%, adjacent 5.5% (p1 = -1.3 cm) | steer.jsonl |
