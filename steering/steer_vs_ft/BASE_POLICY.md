# Base policy (ManiFlow-TB) and base task distribution

2026-12-12. CPU-only desk study. No new sim runs. Sources: the model card and `config.yaml`/`stats.json` in
`/home/behavior/ext/toyblocks/models/maniflow-tb`, the ToyBlocks repo, the HF cards for `allenai/toyblocks-data` and
`allenai/Molmo2-4B-tb`, small HF meta files (about 3 MB: train-set `info/stats/tasks/provenance` plus the val/test
`run_splits`/`smoke_indices`, saved in a scratchpad), local Easy Val/Test parquet, and our 8 clean runs (seed_1
`eval_episodes.json`). Analysis scripts are in the session scratchpad and were not committed. Their logic is
summarised inline.

**Headline.** ManiFlow-TB is trained on "stack 3 blocks" tasks in scenes with 4-10 blocks. Easy_Val_1k is
in-distribution. Easy_Test_1k has held-out block identities. Our 30 "clean" episodes are only **4 goals, all
10-block scenes and 2 plan families**. Per-skill success is about 0.92, flat across position in the sequence, and
whole-task success (0.68) is explained by compounding. No family is at >= 90%, and with p_skill ≈ 0.92 none is
predicted to be.

---

## 1. What ManiFlow-TB was trained on

### 1.1 Datasets

The model card says the data is "three ToyBlocks-generated LeRobot datasets" (`models/maniflow-tb/README.md:46`).
`config.yaml` holds placeholder paths only (`data_root_dir: /path/to/lerobot_dataset_1,_2,_3`). The released
training sets are listed below (HF dataset card "Summary statistics"):

| set | folder | start condition | episodes | frames | mean ep (s) | problems x starts |
|---|---|---|---|---|---|---|
| RG | Easy/Train/Easy_Train | readable (pick & place only) | 31,942 | 27.6 M | 34.6 | 1000 x 32 |
| RH | Medium/Train/Medium_Train | flip-unreadable | 22,467 | 50.5 M | 89.9 | 1000 x 32 |
| RI | Hard/Train/Hard_Train | random orientation | 23,087 | 55.5 M | 96.1 | 1000 x 32 |

**Do the three datasets equal RG+RH+RI?** Very likely, but not verified exactly. The block list in the model's
`stats.json` is exactly the union of the three train-set block pools (27 blocks). The first 22 keys are Hard_Train's
pool in Hard_Train's order, followed by `c, l, p, x, w`, which appear only in Easy and Medium. The numeric stats are
Hard-like: `is_first` mean 4.16e-4 against 4.15e-4 for Hard, and table-height mean 0.0019 against 0.0019 for Hard.
The frame count is 57.08 M against Hard's 55.57 M. This suggests the stats merge kept one dataset's numbers, perhaps
from a pre-`rotidlecut` Hard version. **UNVERIFIED.**

The released datasets were made with these generator runs (train `done_label.json`):
- `oct30_stack3_train_rg_readable_1000x32rs_glyphcolor_symm_sizefix_retrycut_N1`
- `..._rh_flipunread_...`
- `nov02_stack3_train_ri_randori_rotfix_...`

The Easy Val/Test sets were made with `oct29_stack3_val_{rb,ra}_readable_100x16rs_ppe8_once2` (`meta/provenance.json`).

### 1.2 Training details

- **Inputs.** Front and wrist RGB at 224 px, a 9-D state, the skill name as `language_mode: action_only` (pick /
  place / place-on-table / flip / rotate / done; `config.yaml:47-48`), and a target heatmap token from the HL. The
  policy only sees one skill at a time. The whole-task goal comes from the HL.
- **Task family.** One family only: stack three blocks in a given order, with readable glyph orientation
  (`repo/scripts/task_gen/stack_three.py:1-46`, and the HF card "One task family only").
- **Skills (HF card, all 9 sets).**

  | skill | share of steps | share of episodes using it |
  |---|---|---|
  | pnp table→block | 29.6% | 97% |
  | pnp block→table | 20.2% | 78.5% |
  | pnp block→block | 5.6% | 28.5% |
  | pnp table→table | 5.7% | 24.5% |
  | flip (90° tip) | 31.5% | 57% |
  | in-place rotate | 6.4% | 23% |
  | move-to-side | 1.1% | 5% |

  Readable (Easy) sets have "almost no flips or rotates". The median plan is 3 steps for readable, 7 for
  flip-unreadable and 8 for random orientation.

### 1.3 Resolving "three-block manipulation" vs 4-10 blocks

"Three blocks" means **three blocks involved in the goal** (a 3-block tower). It does not mean three blocks in the
scene.

- `stack_three.py:4` reads "--num-blocks MIN MAX blocks per problem (default 4 10), drawn with weight proportional
  to the count (P(4)~8%, P(10)~20%)".
- `stack_three.py:28` reads "Goal: three randomly chosen scene blocks stacked bottom -> middle -> top".
- The HF card says "each scene has 4–10 blocks".
- The other 1-7 blocks are distractors. Some of them are blockers and have to be moved (the BT steps).
- Measured: every one of the 2000 Easy Val/Test episodes has exactly 3 goal blocks.

### 1.4 Distribution comparison

Val and Test are measured from parquet. Train is from the generator and the card. RG per-episode data is not
downloaded (its `meta/episodes` file is 572 MB).

| feature | Train RG (Easy_Train) | Easy_Val_1k (RB) | Easy_Test_1k (RA) |
|---|---|---|---|
| problems / episodes / frames | 1000 / 31,942 / 27.6 M | 100 / 1000 / 0.81 M | 100 / 1000 / 0.82 M |
| block pool | train: letters C D E F G J K L M P Q U V X Y, digits 1 3 5, red blue green white (Easy_Train `stats.json` has no H N S W Z; those are in RH/RI) | same 27-block train pool, including H N S W Z | **held-out**: A R O B T I, 2 4, yellow pink gray purple (none in the model's `stats.json`) |
| goal blocks | 3 | 3 (100%) | 3 (100%) |
| goal conjuncts | 3 structural + clear + 0-3 ori | 4:2%, 5:15%, 6:44%, 7:39% | 4:2%, 5:20%, 6:34%, 7:44% |
| cube side | 3.1-5.0 cm (stats min/max identical) | 7 sizes 3.1-4.9 cm, roughly uniform | same |
| median plan length | 3 (card, readable) | 3 | 3 |
| skills | pnp (almost no flip or rotate) | TB 50%, BT 34%, BB 16%, TT/RE/RO <0.2% | TB 48%, BT 35%, BB 17%, RE/RO 0.3% |

**Blocks in scene (%)**

| n | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| train generator (∝ n) | 8.2 | 10.2 | 12.2 | 14.3 | 16.3 | 18.4 | 20.4 |
| Val | 7 | 8 | 12 | 18 | 11 | 23 | 21 |
| Test | 6 | 6 | 9 | 19 | 19 | 23 | 18 |

**HL steps per episode (%)**

| steps | 1 | 2 | 3 | 4 | 5 | 6+ |
|---|---|---|---|---|---|---|
| Val | 3.0 | 25.8 | 45.0 | 23.9 | 2.2 | 0.1 |
| Test | 2.0 | 24.8 | 48.9 | 21.8 | 2.2 | 0.3 |

**Initial stacking.** The maximum initial stack height is 2 in 96% (Val) and 94% (Test) of episodes. The generator
caps initial towers (`--max-init-stack`). The number of blocks already sitting on another block at the start:

| blocks stacked at start | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Val | 4% | 19% | 26% | 37% | 12% | 2% |

The final stack height is always 3.

### 1.5 Are we out of distribution?

- **Easy_Val: no.** It uses the same generator, train block pool, readable start and ranges, with disjoint goals and
  starts. The HF card says "RB, RD and RF match the conditions of the three training sets". Minor caveats: the
  generator snapshot differs (oct29 val vs oct30 `sizefix/symm` train; effect UNVERIFIED), and letters H N S W Z
  are seen only in the Medium/Hard train sets.
- **Easy_Test: yes, in object identity only.** It uses held-out glyphs and colours with the same task and layout
  ranges. This is the "unseen blocks" split. Published Molmo2+ManiFlow results are 55.5% on seen blocks and 44.5%
  on unseen (`repo/website/experiments.html`, Molmo2 card).

---

## 2. Our 30 clean eval episodes (Easy Val 0-29)

**All 30 episodes have 10 blocks and come from only 4 PDDL problems.** Val episode indices are interleaved by
problem, 10 starts per problem. Within a problem only block positions, cube size and so on vary. The plan family is
fixed per problem.

| problem (suffix) | episodes | tower bottom/mid/top | goal ori conjuncts | plan family | HL plan | sub-goals | success /8 runs (per ep) |
|---|---|---|---|---|---|---|---|
| ..2391_0365 | 1-4, 10-13, 18, 19 | blue / P / 3 | P∈{o2,o4}, 3=o2 | TB,TB | P→blue; 3→P | 4 | 6,6,0,7,8,7,8,5,5,6 |
| ..4112_2464 | 0, 5-9, 14-17 | J / white / blue | J=o2 | TB,TB | white→J; blue→white | 4 | 3,6,7,8,3,7,8,6,5,3 |
| ..2844_4354 | 20-22, 27, 28 | Y / H / 5 | Y, H∈{o2,o10}, 5 | BT,TB,BB | D off H→table; H→Y; 5 (from blue)→H | 6 | 4,6,4,8,3 |
| ..6324_4373 | 23-26, 29 | white / 5 / E | 5, E | BT,TB,BB | S off white→table; 5→white; E (from 1)→5 | 6 | 3,5,5,4,6 |

TB = table→block, BT = block→table, BB = block→block. Expert lengths are 486-826 frames (19-33 s). Cube sizes cover
all 7 values.

Representative examples:
1. **Ep 12, TB,TB, 8/8.** A 10-block scene. Blue cube, P and 3 all start on the table and readable, and one unrelated
   2-stack stands elsewhere. Pick P → place on blue. Pick 3 → place on P. P may show upper or lower case (o2/o4).
2. **Ep 3, same goal, 0/8.** It has a 4.7 cm cube (the hardest bucket: 0.42 pooled). It repeatedly ends with
   every sub-goal passed but an orientation conjunct unmet (a final-gate failure), or collides.
3. **Ep 20, BT,TB,BB.** Goal Y/H/5. D sits on H, so D is first unstacked to the table. Then H goes onto Y, then 5 is
   lifted off the blue cube onto H. Six sub-goals, with picks from stacks and a place onto a 2-high tower.
4. **Ep 23, BT,TB,BB.** Goal white/5/E. S is moved off the white cube, then 5 goes onto white, then E goes from
   block 1 onto 5. Colour cubes have no orientation goal.

---

## 3. Per-skill vs whole-task (8 clean runs, 240 episode-runs)

Run totals (success / collision / no-collision fail):

| run | success | collision | no-collision fail |
|---|---|---|---|
| official | 24 | 5 | 1 |
| official r2 | 20 | 4 | 6 |
| official r3 | 22 | 3 | 5 |
| none | 19 | 6 | 5 |
| none r2 | 20 | 6 | 4 |
| none r3 | 22 | 4 | 4 |
| guide | 18 | 2 | 10 |
| guide+trajopt | 17 | 4 | 9 |

Pooled: **162/240 = 0.675**. Frozen only (the 6 gateA runs): 127/180 = 0.71 [0.64, 0.77].

A sub-goal succeeds only if it completes without knocking a non-target block (`repo/src/toyblocks/eval/run_eval.py:348-362`).

**Per skill**

| skill | all 8 runs | frozen 6 runs |
|---|---|---|
| pick | 489/541 = 0.904 [0.88, 0.93] | 370/404 = 0.916 |
| place on block | 381/416 = 0.916 [0.89, 0.94] | 292/314 = 0.930 |
| place on table | 67/73 = 0.918 [0.83, 0.96] | 54/56 = 0.964 |

There are no flip or rotate sub-goals in these episodes.

**Position in sequence (all 8 runs)**

| sub-goal index | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| success rate | 0.93 | 0.90 | 0.90 | 0.92 | 0.89 | 0.92 |

The rate is flat. There is no sign of within-episode degradation.

**By sequence length and family**

| family | eps | all 8 runs | frozen 6 runs | official 3 runs |
|---|---|---|---|---|
| TB,TB | 20 | 114/160 = 0.71 [0.64, 0.78] | 0.71 | 0.70 |
| BT,TB,BB | 10 | 48/80 = 0.60 [0.49, 0.70] | 0.70 | 0.80 |

**Compounding check.** Each episode's predicted success is the product of the per-kind rates over its sub-goals. The
pooled mean prediction is 0.646 against 0.675 observed. By length, 2 steps predict 0.685 against 0.713 observed, and
3 steps predict 0.569 against 0.600. **Independent per-step failures explain the whole-task rate.** The
per-episode spread is large, though: successes/8 range from 0 to 8, and runs disagree on 6-13 of the 30 episodes.

**Failure categories (78 failures pooled)**

| category | count | share of failures |
|---|---|---|
| collision during pick (knocks a neighbour while grasping in clutter) | 16 | 21% |
| collision during place-on-block | 15 | 19% |
| collision during place-on-table | 3 | 4% |
| no-collision timeout at pick (3x expert time) | 16 | 21% |
| no-collision timeout at place-on-block | 14 | 18% |
| no-collision timeout at place-on-table | 2 | 3% |
| final gate (all sub-goals OK, goal false) | 12 | 15% |

Within the 12 final-gate failures, 9 have an orientation conjunct unmet and 3 have every conjunct true at the end
but no success (cause UNVERIFIED).

In total, collisions account for 44% of failures and timeouts for 41%. Timeouts are split about evenly between pick
and place. The steering arms (guide, guide+trajopt) cut collisions but add timeouts.

**Cube size (all 8 runs).** The 4.7 cm bucket has 10/24 = 0.42 success. Every other size is 0.64-0.83. The
confound with episode 3 is not separated.

**Is there a reliable (>= 90%) clean family?** No, among those we evaluated. Both families sit at 0.60-0.71. Using
the frozen per-skill rates (pick 0.916, place on block 0.93, place on table 0.964), the predicted family success is:

| family | predicted | Val eps (problems) | Test eps (problems) |
|---|---|---|---|
| TB (1 step) | 0.85 | 20 (2) | 20 (2) |
| BB (1 step) | 0.85 | 10 (1) | 0 |
| BT,TB | 0.75 | 10 (1) | 40 (4) |
| TB,TB / BB,TB / TB,BB / BB,BB | 0.73 | 100 / 70 / 59 / 19 | 99 / 59 / 30 / 20 |
| BT,TB,TB (the most common family) | 0.64 | 260 (26) | 229 (23) |
| BT,TB,BB / BT,BB,TB / BT,BB,BB / BB,BT,TB / TB,BT,TB | 0.64 | 70 / 40 / 60 / 10 / 10 | 70 / 110 / 50 / 30 / 0 |
| 4-step families | 0.57 | 239 | 218 |
| 5-step families | 0.50 | 20 | 20 |

Weighted over the whole Easy_Val distribution, the prediction is about 0.65. That matches the model card's 54-59%
(128 held-out val episodes, oracle HL, 3x timeout; `README.md:84-104`).

Even single pick-and-place families are predicted at about 0.85, not 0.90. Caveat: the per-skill rates come only
from **10-block** scenes. Per-skill success in 4-6 block scenes may be higher, but this is **UNVERIFIED**: we have
zero rollouts there.

---

## 4. Other checkpoints, task families, datasets and policies

- **HF org `allenai`, ToyBlocks collection.** It contains only `allenai/maniflow-tb` (LL, 322.5 M parameters),
  `allenai/Molmo2-4B-tb` (HL), and `allenai/toyblocks-data`. Searches for other ToyBlocks or ManiFlow models
  return nothing. **No stronger released LL exists.**
- **Molmo2-4B-tb (HL).** Molmo2-4B fine-tuned for 6k steps on three-block stacking episodes. Actions are pick,
  place, flip (4 directions), rotate (cw/ccw) and done, each with a pointed target. It needs about 20 GB in bf16.
  Its closed-loop results (200 episodes each):

  | level | motion planner, seen | motion planner, unseen | ManiFlow, seen | ManiFlow, unseen |
  |---|---|---|---|---|
  | Easy | 97.5 | 81.0 | 55.5 | 44.5 |
  | Medium | 53.5 | 36.5 | 35.5 | 12.5 |
  | Hard | 31.5 | 14.5 | 17.0 | 10.0 |

- **Difficulty levels.** Easy (readable start), Medium (flip-unreadable) and Hard (random orientation). Each has
  Train, Val (seen blocks) and Test (held-out blocks) at 1k episodes each. Configs: `easy_*`, `medium_*`, `hard_*`.
- **Eval policies in the repo.** `launch_eval.py --policy {maniflow, molmo2_maniflow}`, `--ll-oracle` (cuRobo
  skills as LL), and `--replay` (`repo/scripts/launch_eval.py:149`). The datasets also ship official 5x200-episode
  `run_splits.json` (each run covers 95-98 of the 100 problems) and a 256-episode `smoke_indices.json` that covers
  all 100 problems.
- **Internal, unreleased ManiFlow checkpoints.** `agentic_robotics/.../maniflow_config.py:110-160` names stack2,
  stack3 and stack4 mixtures and earlier datasets (`oct06_stack3_1000x32`, `oct12_stack4_rg855_1450x32`). The
  weights are not on HF.
- **Other task generators.** `scripts/task_gen/{pnp,flip,rotate,search,find_as,play_scene}.py`, plus stack_two and
  stack_four mentioned at `stack_three.py:43`. Hand tasks live in `src/toyblocks/tasks/{align,flip,isolate,lift,
  pile,push_stacked,reach,rotate,r_on_red}`. The website VLA study fine-tunes ManiFlow, π0.5 and MolmoAct 2 on
  Stack/Unstack/Flip/Rotate with 1k demonstrations each. Those checkpoints are not released (UNVERIFIED that they
  are available anywhere).
- **TAMPER** (`repo/docs/tamper.md`). A DAgger-style loop that captures failure states in eval and plans expert
  demos from them. It is the repo's built-in fine-tuning path and the natural "fine-tune" arm for us.

## 5. Known failure modes and reported rates (repo/docs)

- **Single skills in sim: ManiFlow 80.0% (990/1237); real robot 81.1% (43/53)** (`website/experiments.html`, sim-to-real).
- The HF card says "policies trained on earlier data often hit neighbouring blocks". The planner margin was then
  increased, so grasps with less than 1 cm clearance fell from 11.3% to 1.8%. Collisions with neighbours are the
  known dominant LL failure, which matches our 44%.
- The HF card also notes that there is no recovery or failure data in training (failed attempts were cut,
  "retrycut"). This is consistent with our no-collision timeouts: the policy stalls or retries and never recovers.
- The model card reports run-to-run nondeterminism: two runs agree on only 82-97 of 128 episodes. We see the same
  (6-13 of 30 discordant).
- With the default 30 s limit, only 26-28 of 128 episodes succeed, so the 3x expert timeout matters
  (`README.md:89-91`).
- Datagen notes (`docs/hvla_tamp_eval_tasks.md:414-427`) cover the expert, not the policy: reorient plus stack is
  the attrition bottleneck, and chained `on_right` pushes fail beyond 3 blocks.
- No per-skill table for the released checkpoint exists in the repo. `scripts/skill_success_from_eval_run.py`
  computes it from an eval dir.

---

## Recommendations for the base task distribution

1. **Stop using Val 0-29 as "the" clean set.** It is 4 goals, all 10-block scenes, and its effective sample size is
   far below 30 because episodes cluster within a problem. Build splits **by problem**.
2. **Default base distribution.** Use the short-horizon pick-and-place families (<= 2 pnp steps: TB, BB, BT,TB,
   TB,TB, BB,TB, TB,BB, BB,BB). There are 288 Val episodes over 29 problems and 268 Test episodes over 27
   problems, with 4-10 blocks. Predicted success is about 0.73-0.85. That leaves room for steering gains, and the
   tasks stay in-distribution.
   - **Dev:** about 15 of the 29 Val problems, 2-3 starts each (≈ 40 episodes).
   - **Held-out ID:** the other 14 Val problems.
   - **OOD:** Easy_Test short families (held-out blocks).
3. **To get a truly reliable (>= 90%) base,** first measure scene-size dependence. Run the frozen policy on a
   problem-stratified screen, for example `smoke_indices.json` (256 episodes, 100 problems) or a single official
   `run_splits` run (200 episodes, ~96 problems). Use at least 20 rollouts per cell. If 4-6 block scenes give
   p_skill ≈ 0.95+, define base = (<= 2 steps) ∧ (<= 6 blocks). That subset is 79 Val episodes (8 problems) and
   100 Test episodes (10 problems), so it is thin. Otherwise accept a base of about 0.75-0.85, or move to per-skill episodes
   (`--init-after-hl-action` starts from the recorded state after k HL actions) to get single-skill units at about
   0.92.
4. **Long-horizon target distribution.** Use 3-4 step families (BT,TB,TB has 260 Val / 229 Test episodes), where
   compounding predicts 0.57-0.64. This is the regime where per-step steering gains should multiply. Hard and Medium
   (flip/rotate) are a further OOD axis, but they also change which skills are used.
5. Always pair by (problem, instance) across conditions. Repeat-run noise is large: 6-13 of 30 episodes flip between
   runs.
