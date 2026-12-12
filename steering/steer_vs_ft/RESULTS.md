# RESULTS

Quantitative results only, newest first. Every row: condition, n (paired units), metric, CI / test, artifact path.

| Date | Experiment | Condition | n | Result | Artifacts |
|---|---|---|---|---|---|
| 2026-12-11 | FK check | tb/fk.py vs recorded link poses (Easy val) | 40 frames | max pos err 3.8e-6 m | — |
| 2026-12-12 | Gate A: clean Easy Val 0-29, official server+client, oracle HL, 3x timeout | success 24/30 = 0.80 [0.63,0.90] (gate >= 24/30: PASS); collision 5/30; pick 69/70, place 63/69; 16 min wall, 10 envs | runs/gateA_official |
| 2026-12-12 | Frozen (our stack, steering off) clean Val 0-29 | 19/30 = 0.63 [0.46,0.78]; collision 6/30; 5 no-collision timeouts | runs/gateA_none |
| 2026-12-12 | Frozen, ontop (blocker on target; oracle relocates it first) | 13/30 = 0.43 [0.27,0.61]; collision 14/30; vs clean +6/-12 p=0.24 | runs/p_ontop_none | **INVALID (generator v1, spawn artifacts)**
| 2026-12-12 | Frozen, adjacent 5 mm neighbour | 8/22 = 0.36 [0.20,0.57]; collision 11/22; pick 17/31; vs clean +2/-8 p=0.11 | runs/p_adj005_none | **INVALID (generator v1, spawn artifacts)**
| 2026-12-12 | Checker predicted penetration (min_clear<0) per call*env | clean 1.3%, ontop 2.3%, adjacent 5.5% (p1 = -1.3 cm) | steer.jsonl |
| 2026-12-12 | Noise floor, clean Val 0-29, 3 repeats each | official 24/20/22, stack-none 19/20/22; repeat runs discordant on 6-13/30 | runs/gateA_* |
| 2026-12-12 | Clean + steering (stack) | guide 18/30 (knocks 2/30), guide+trajopt 17/30 (4/30) vs off 19/30 (6/30); n.s. | runs/clean_guide, clean_gt |
| 2026-12-12 | Checker vs outcome (AUC, per episode) | clean 0.79-0.97; ontop 0.73; adjacent 0.58; tower 0.14 (v1 scenes, partly artifacts) | steer.jsonl "ep" |
| 2026-12-12 | All perturbed runs Dec 12 04:29-11:22 | INVALID: generator v1 spawn artifacts (validator flags 100% of early knocks) | runs/_gen1_invalid |
| 2026-12-12 | v2 adjacent 5 mm, frozen (40 eps, 0 spawn knocks) | skill1 18/40 = 0.45 [0.31,0.60] (clean ~0.88); task 14/40; knocks 18/40; pick attempts 39/62 | runs/g2_adj_none |
| 2026-12-12 | v2 adjacent 5 mm, frozen repeat (probe run) | skill1 16/40 (vs 18/40; discordant 22/40 -> large within-scene noise) | runs/g2_adj_probe |
| 2026-12-12 | Support (probe K=8, adjacent 5 mm) | chunk spread median 1.0 cm; 7.6% of calls have a risky executed draw, of which only 40% have >=1 clear sample; episodes with a 0/8-clear risky call: 21/40, skill1 0.24 vs 0.65 when never risky | g2_adj_probe/steer.jsonl |
| 2026-12-12 | Checker vs EXECUTED state (adjacent 5 mm) | 16/16 knocks had executed clearance <= 1 cm within ~30 steps before (8 <= 0, 8 in 0-1 cm: model ~1 cm optimistic); contact part: inner fingers 14, carried block 2; 0 misses; 12/44 penetration readings in knock-free episodes | g2_adj_probe/exec.jsonl |
| 2026-12-12 | **Adjacent 5 mm, arms vs mean of 2 frozen repeats (40 paired)** | skill1: adaptive +17.5 pts [+5,+30] p=0.014; bon(best-of-8, selection baseline) +15.0 [+1,+29] p=0.07; always-on guide +5.0 n.s. Task: adaptive +18.8 p=0.009, bon +16.3 p=0.04, guide -3.7 n.s. Knocks: adaptive -22.5 p=0.009, guide -17.5 p=0.03, bon -15 p=0.10 | runs/g2_adj_* , tb/paired_multi.py |
| 2026-12-12 | Adjacent mechanism + compute | adaptive guides 5.9% of env-calls, clears 92% of risky chunks (-0.8 -> +1.5 cm); bon: clear sample existed in 33% of risky draws, selected chunk clear 54%. Latency per 10-env call: none 0.34 s, adaptive 0.37 (p90 0.90), guide 0.55, bon/probe 1.36 | steer.jsonl |
| 2026-12-12 | v2 tower:2 (target inside a 2-block tower context), frozen x2 (29 eps) | skill1 20/29 and 18/29 (mean 0.66); task mean 0.47; knocks mean 0.43 | runs/g2_tow_none, g2_tow_probe |
| 2026-12-12 | **Tower:2 arms vs mean of 2 frozen repeats (29 paired)** | skill1: adaptive +17.2 pts [+1.7,+32.8] p=0.063; bon +10.3 n.s.; guide +6.9 n.s. Task: bon +22.4 [+3,+40] p=0.04; adaptive +12.1 n.s.; guide -1.7 n.s. Knocks: guide -32.8 p=0.003; adaptive -25.9 p=0.027; bon -25.9 p=0.008 | runs/g2_tow_* |
| 2026-12-12 | Tower:2 support / gating | adaptive guided 5.0% of env-calls, cleared 85% of risky chunks (median -1.0 -> +1.4 cm). Support, CONSISTENT definitions (risky = executed draw penetrates; pooled probe+bon runs): >=1 of 8 samples non-penetrating: adjacent 0.62 (n=194), tower 0.68 (n=68); >=1 sample with >=1 cm clearance: adjacent 0.37, tower 0.44. (Earlier '40% adjacent' was the 1 cm definition; '58% tower' the 0 cm one: not comparable.) bon selected chunk non-penetrating: adjacent 0.54, tower 0.74; guidance: 0.92 / 0.85 | g2_tow_*/steer.jsonl |
| 2026-12-12 | Exec checker vs knocks (tower, frozen) | 11 knocks: inner/outer fingers 8, carried 3. 8/11 with executed clearance <= 1 cm in prior 30 steps; 3 near-misses at 1.15-1.7 cm (sampling every 5 steps; one indirect: carried block near block_blue, block_p displaced) | g2_tow_none/exec.jsonl |
| 2026-12-12 | Variance decomposition (ICC(1), tb/var_decomp.py) | clean 6 repeats: task share 0.17 [0,0.33], skill1 0.20; adjacent 5 mm 2 repeats: skill1 0.00 [0,0.18] (discordant 22/40, = independent coin flips at p=0.43); tower:2: skill1 0.40 [0.02,0.72], task 0.39 | gateA_*, g2_*_none/probe |
| 2026-12-12 | Arm success by frozen stratum (skill1; frozen 0/2, 1/2, 2/2 ok) | adjacent: adapt 2/12, 16/22, 6/6; guide 4/12, 11/22, 4/6; bon 3/12, 15/22, 5/6. Tower: adapt 3/6, 7/8, 14/15; guide 3/6, 5/8, 13/15. Small cells, and the strata are noisy (regression to the mean) -> descriptive only | g2_* |
| 2026-12-12 | CORRECTION (support comparison) | tower vs adjacent support is similar once definitions match (see tower support row); the 15:10 claim that selection works better on towers because support is wider is withdrawn |  |
