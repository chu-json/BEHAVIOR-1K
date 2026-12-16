# FT dataset audit (2026-12-16, before any FT training)

Scope: the expert demonstration sets for the fine-tuning arms (ft_reach14, ft_adj5, ft_tow3, ft_clean). Training is
gated on this audit: `ft_train.sh` waits for `spec/AUDIT_OK`, refuses roots without both RGB streams, and always
applies the audit's drop list through the loader's own `--filter_config` hook (`tb/ft_episode_filter.py`).
Numbers below are for the families finished so far (reach14 complete; adj5 seed 0). `tb/ft_audit_all.sh` (unit
tb-ftaudit) re-runs everything on the final merged data and signs off only if all automatic checks pass;
results land in `/home/behavior/ext/toyblocks/spec/audit/` (`checks.json`, `*.final.json`, `droplist.json`).

Tools: `tb/ft_audit.py` (knocks, provenance, perturbation geometry, HL order), `tb/ft_audit_init.py` (initial
scene vs Val, symbolic readout, final orientation vs Val), `tb/ft_droplist.py`, `tb/ft_inspect_batches.py`,
`tb/make_final_split.py`.

## 1. Does expert success guarantee the eval's no-knock criterion? **No.**

- vecgen success = each skill's effect check (`engine.py:_verify_pending`) + final goal facts
  (`_unmet_goals` -> `goal_facts_satisfied`). Nothing checks displacement of other blocks. A failed skill is
  retried from a snapshot (the failed attempt is dropped from the recording), and the expert can re-plan from the
  live state, so a knock that leaves the goal facts satisfiable still ends in `blocks_success`.
- Eval (`run_eval.py:_CollisionMonitor`): a block that is not the current HL step's target moving > 2 cm or > 15 deg
  from its reference pose (episode start, or when it last stopped being a target) is a knock.
- Replaying exactly that rule on the recorded object poses (target = the HL action's moved block):

| family | demos | demos with a knock | where |
|---|---|---|---|
| reach14 | 227 | 14 (6.2%) | all in source eps 920-929 (one problem): grasping block_red1 tilts/shifts block_c (12 in grasp_delta, 2 in gripper_close) |
| adj5 (seed 0) | 110 | 6 (5.5%) | 3 grasp_delta, 1 gripper_close, 1 rotate, 1 reorient; median first displacement 1.95 cm |

All knock demos are dropped from training.

## 2. Initial geometry and the perturbation after capture/reset/settle

- Unmoved blocks: frame-0 pose vs the source Val episode's frame 0: max xy deviation 0.4 mm (reach14), 0.6 mm
  (adj5); z identical; 0 demos > 1 cm. The physical scene is the intended one.
- Perturbed blocks vs the served spec: median 0.0 cm, max 0.03 cm (both families); none missing.
- Adjacent: the pick target-to-neighbour face gap is 5.0 mm at frame 0 (p10 4.8, p90 5.0) and still 5.0 mm
  (p10 4.8, p90 5.1) at the frame the expert starts grasping the target; 2/110 > 15 mm.
- HL order: the distractor/perturbed block is never moved before the pick (0/110 adj5, 0/227 reach14). The first HL
  step is the served pick in 97/110 (adj5) and 207/227 (reach14); otherwise the expert first rotates some block.
- **Symbolic readout differs from Val** (physical poses equal, symbols not): the vecgen `--init-from-scene` readout
  disagrees with the dataset's high-level state in 30/227 reach14 demos (21 lose stacks: `(on a b)` read as
  on_table) and 65/110 adj5 demos (mostly `ori_of` read as a different face/yaw). Consequence: extra HL steps the
  eval oracle never commands (rotate unrelated blocks; move target table-to-table, rotate it, then stack).
  Val's own plans for the same scenes are pure pick-and-place (rotate+reorient+table_table+move_to_side 0.15% of
  frames in Val vs 11% in reach14). These steps are physically valid and correctly labelled for the policy
  (language "rotate cw"/"pick"/"place" + heatmap), so they are kept; final goal orientations agree with Val's own
  successful episode within 20 deg for 812/837 goal ori facts; demos with a goal block > 45 deg off (3 in reach14)
  are dropped. Root cause of the readout mismatch not yet pinned down (scene-profile ids are renumbered
  6->0, 2->4, 7->5, 5->1, 3->3 in the autogen env package; to check).

## 3. Overlap and duplicates

- Val = 100 generator problems x 10 layouts (same goal text and block set within a problem).
- FT sources (from `tamper_failures.json`, per demo via `source_problem`): reach14 117 unique source eps (204-929),
  adj5 110 (204-928), tower3 22 captured (206-929). Overlap with Val 0-199: none.
- **But tower eval runs used Val up to 238** (sw_tow3/g2_tow up to 209, sw_tow1 up to 238): base scenes
  206, 207, 209, 210-238 were in the FT source pools (tower3 sources 206 and 209 = the identical perturbed scene).
  Fixed: every problem containing any episode served by any eval run is excluded from FT training (16 problems).
- Problem-level: steering dev scenes 0-119 (13 problems) share no problem with FT sources; Val 180-199 shares
  problems with 200-209 (excluded now). No eval layout lies within 3 cm (max block xy) of any training layout.
- Duplicate initial layouts across source episodes: 0.
- Unique source scenes are reported separately from demo counts (2 seeds per scene for reach14/adj5, 4 for tower3).

## 4. Decoded training batches (exact ftmix dataloader, CPU)

- Filter: `[DropListedEpisodes] dropped 94 (verified source_problem), kept 133` on reach14; the list is checked
  against each table's source_problem and the run aborts on any mismatch. Train 129 eps / 89,890 samples, val 6.
- Batch: front_rgb + gripper_rgb (8,1,3,224,224) float, per-sample std >= 0.13 (no blank frames; grid image in
  `spec/audit/inspect_reach14/batch0_grid.png`), agent_pos (8,1,9), target heatmap (8,1,3,224,224), action (8,50,9)
  in [-1,1], language = skill word ("pick" 32, "place" 26, "rotate cw" 4, "done" 2 of 64 samples).
  739 frames with an empty goal.action are skipped by the loader (0.4%); target_xy is NaN on some frames
  (goal.position NaN; the model gives those a zero heatmap, ditx.py:579).
- Normalisation: the released stats.json is copied into every root (band q01-q99 of the released training set).
  **The expert's actions leave that band far more often than the policy's own data**: rows with any arm joint
  target outside [q01, q99]: Val 1.0%, reach14 23.6% (kept demos 21.4%), adj5 21.0%, pilot 14.6%; it happens in
  every step type (grasp/place 26-35%, reorient 50-94%). Adj5's biggest difference is the wrist (joint 7 median
  |diff| 1.53 rad at the target grasp vs Val on the same scene: the expert grasps across the gap). Training labels
  there are clipped to +-1, and **the ToyBlocks server clips every denormalised arm target to the same band**
  (`maniflow_serving_utils.py:675`), so the frozen policy, every steering method (they act before this clip) and an
  FT with the released stats share one action box. The main FT arms keep the released stats (same action space as
  frozen/steering); a wider-band FT is a separate, later arm ("expand the action support"), not mixed into them.

## 5. Untouched final split (`splits/final_holdout.json`)

- 80 Val episodes, 8 problems that no run has served and FT never trains on: 50 from 120-179 (clean-only problems)
  + 3 problems drawn at random (seed 0) among those serving reach:0.14 and adjacent:0.005 (30 eps each).
  Servability is per problem (all 10 layouts serve or none), so a random problem draw gave 0 perturbed scenes;
  the draw is stratified for that reason. Tower:3 is not held out (only 4 untouched problems serve it; the tower
  FT data is already 22 scenes); final tower claims rest on dev scenes + Easy_Test (held-out block identities).
- Use once, at the end, for every arm. Not for steering development.
- FT may use 746 of Val 200-999 (24 problems excluded: 16 eval-touched, 8 hold-out).

## Training drop list (reach14 so far)

227 demos -> 133 kept (68 unique source scenes): 78 excluded problems, 14 knocks, 3 final-orientation flips.
