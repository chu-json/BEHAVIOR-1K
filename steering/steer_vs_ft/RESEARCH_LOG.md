# RESEARCH_LOG (chronological)

## 2026-12-11 (evening) — kickoff
- New direction from the user: "When should we fine-tune a robot policy, and when is inference-time steering
  sufficient?" Lab proposal saved as RESEARCH_PROPOSAL.md. Earlier work (steering/NOTES.md) reused as lessons:
  - Input-side visual prompts break fine-tuned VLAs (Comet tint 3/20); fine-tuned VLAs are prompt-blind; best-of-N
    is useless when samples have no spread (Comet 0.8 cm) -> measure sample spread before relying on selection.
  - Physical clutter failures are physical, not visual (invisible clutter did not help, Phase 0b) -> geometric
    constraint costs are the right channel.
  - Help that changes WHERE the robot goes (approach assist, retry) was the only thing that helped Comet/RLC.
  - Specialisation erased other tasks (Comet radio SFT: trash Q 0.33 -> 0.00, shoes 0.59 -> 0.00, p < 0.005).
- Platform: ToyBlocks + ManiFlow-TB chosen (see ROADMAP). Installed at /home/behavior/ext/toyblocks (repo @6fcb877,
  uv venv 20 GB, assets). ManiFlow-TB weights at ext/toyblocks/models/maniflow-tb (616 MB).
- Observed facts from the dataset/model card: scenes already have 4-10 blocks (distractor clutter is in-distribution);
  even clean held-out episodes end in a collision 30-38/128 times; two identical runs agree on 82-97/128 episodes
  (non-deterministic GPU physics) -> need paired designs and repeated runs.
- FK (tb/fk.py, torch, URDF + cuRobo spheres): matches recorded link poses to 4 um; EE = robotiq_arg2f_base_link.
- GPU busy with the BEHAVIOR forgetting test until ~04:00; deferred franka-rest (marker file
  ext/logs/franka_rest.started explains how to run it later).
- Literature agent: no paper predicts the cheapest sufficient intervention; "steering only reweights the support" is
  stated but never measured. Risk: a predictor that is just best-of-N + threshold looks trivial -> the model must be
  quantitative (compounding over decisions, separate support / checker / execution failures).
- 22:20 User feedback: best-of-N is NOT steering (outdated). Removed from the plan; steering arms = flow guidance,
  chunk trajectory optimization, heatmap/subgoal input, hierarchical re-sequencing. Frozen samples only as a
  support diagnostic. Saved to memory.
- Built the steering stack (tb/): cost.py (FK spheres + carried block vs protected boxes), steer_server.py
  (SteeredAdapter: guide / trajopt / both, logs predicted clearance per call), eval_steer.py (client hook: block
  boxes + protected mask from the eval's own collision monitor), steer_queue.py (perturbed setups: tower:H,
  adjacent:G, ontop), run_eval.sh + run_eval_pipeline_steer.sh (copied official pipeline with swappable parts),
  analyze.py (paired sign test + bootstrap).
- Checker calibration on 15.5k expert frames: predicted penetration on 0.17% of frames at 0 margin, 0% above 5 mm;
  arm links >= 9 cm from protected blocks. Geometry matches the cuRobo expert.
- Offline server smoke (fake obs, box put on the frozen EE path): frozen penetrates 4-5 cm; guide clears 3/4
  (clip-saturated every step, max |dq| 0.30 rad); trajopt clears to ~0 with max |dq| 0.14 rad; both clears 4/4.
  0.4-1.0 s per batched call. Plumbing only (fake images).
- Queue tb-day1 waits for the forgetting test (ETA ~04:00): gate official 0-29, gate via our stack (mode none),
  frozen pilots ontop / adjacent:0.005 / tower:2.
- Oracle HL reconstructs the PDDL state from the sim and replans -> a blocker stacked on the target is relocated by
  the oracle automatically (a built-in "frozen hierarchy" arm). Protected-permission variants will need the
  oracle to treat a block as immovable.
- 22:40 Permission plumbing. Correction to the note above: the oracle builds its first plan from the *recorded*
  high_level_state (stale after a perturbation) and gates it against the recorded first action; it only replans from
  the live sim when a step's preconditions fail. eval_steer.py now patches OracleHLController after import: perturbed
  setups use the rewritten state, the recording gate is skipped, and `protected` blocks are removed from :objects
  (the live replan also only sees blocks of the plan's state, so they stay invisible). No plan -> logged to
  abstain.jsonl, then the permission-blind plan is executed so we can measure the cost of not abstaining.
  Offline FF check (tb/plan_check.py, same problem the oracle builds): ontop movable 30/30 feasible (first step moves
  the blocker), ontop protected 0/30 (abstain is the correct answer); adjacent / tower feasible either way (they don't
  block the pick symbolically; protection only changes which contacts are forbidden).
- 23:00 analyze.py pairs on source_dataset_episode_id (checked against wandb_logging.py); success_once already
  excludes collision episodes in ToyBlocks (run_eval.py:2581) = the proposal's primary metric. Queued tb-day2.
  Agent researching the fine-tune recipe (vecgen from perturbed scenes -> render -> ManiFlow fine-tune) -> FT_RECIPE.md.
- 23:40 FT_RECIPE.md (agent): bridge perturbed setups -> vecgen via TAMPER capture (zero-action 2 s eval with
  steer_queue, relative-joint control so zero = hold) -> run_tamper_pipeline --record-videos -> annotate_target_xy
  -> merge. Fine-tune with train_maniflow.py --pretrained_checkpoint (+4 release filter flags). Pitfalls: MUST copy
  released stats.json over training meta/stats.json (perturbed data ranges are narrower); --grad_accum is a no-op on
  AdamW path; full Easy_Train is 1.7 TB (won't fit) -> retention mixture = same pipeline with --perturb none on
  held-out Val 200-999. Train/eval split: train on Val 200-999 (perturb seed != 0), eval on Val 0-119.
- 04:15 Gate A PASS: official ManiFlow-TB on clean Val 0-29 = 24/30 (collision 5/30). Model card ~0.55 on 128 eps; first 30 easier or noise. 16 min / 30 eps -> day-2 queue ~3 h.
- 04:20 Gate A failures: 5/6 are collisions, all during a PLACE (4 stacking onto a block, 1 place-on-table); ep_000003 completed all sub-goals but failed the final gate (settle/orientation?). => even 'clean' failures are in-distribution clutter contacts at placement -> clean_guide (day 2) directly tests IDEAS 1.4.
- 04:45 gateA_none (our stack, steering off) 19/30 vs official 24/30 (+2/-7, sign p=0.18). Failure mode differs:
  stack run has 5 no-collision timeouts (stuck at pick/place 3x expert time), official had 0. Investigated:
  equiv_test.py shows the server output is BIT-IDENTICAL to the official adapter (same seed+obs, steer keys present);
  predict_action/sample_ode/slicing identical; client hook only adds keys; no LL latency adaptation in the client.
  Most likely GPU-physics nondeterminism (the model card's 128-ep rate ~0.55 is closer to 19/30 than 24/30).
  Day-2 comparisons are all within-stack, so unaffected either way. Queued tb-noise (after day 2): 2 more official +
  2 more stack-none repeats of the gate to measure the noise floor directly.
- 05:10 Day-1 frozen pilots: ontop 13/30 (collision 47%), adjacent 8/22 (collision 50%, picks fail next to the
  neighbour: 17/31). Tower run CRASHED: eval task slots built from all requested indices (0-119) vs the 20 the
  perturbed queue serves -> cube-scale slot mismatch. Fix: run_eval.sh asks steer_queue (--dry --dump) for the
  servable list and passes it explicitly. Day-2 tower/adjacent runs pick this up (run_eval is re-read per run).
  Tower baseline + episode-linked adjacent repeat added to tb-noise (after day 2).
- Checker sensitivity: predicted penetration rises clean 1.3% -> adjacent 5.5% of calls, but collisions are 50%:
  per-episode linkage needed to measure checker recall (probe P1). Added steer_episode_ids to the client -> server
  log ("ep"); equivalence re-verified (bit-identical).

## 2026-12-12 (day 2)
- 11:20 Day-2 + noise queues done. Noise floor: official 24/20/22, stack-none 19/20/22 -> stack == official; repeat
  runs disagree on 6-13/30 episodes. Clean steering: guide 18/30, guide+trajopt 17/30 vs 19/30 (n.s.), but guidance
  cut clean knocks 6 -> 2/30 (failures shift to other modes).
- Checker-vs-outcome (probe P1, per episode, AUC of min predicted clearance for "knocked"): clean 0.79-0.97 (checker
  predicts real knocks well), ontop 0.73, adjacent 0.58, tower 0.14 (inverted!).
- 11:40 **Perturbation generator v1 was broken.** Many perturbed "collisions" ended at step 1-4: spawn artifacts, not
  robot contact. Causes: (1) moved blocks could be supports -> their load fell; (2) adjacent neighbour offset along
  world y while copying the target's yaw -> footprints overlapped unless yaw within ~30 deg of an axis; (3) clearance
  1.15*side too small for rotated blocks; (4) tables vary in height per episode, blocks at z<0 were treated as absent.
  Added `validate()` (2D OBB overlap via SAT + support check): 0/120 false alarms on original setups; on v1 setups it
  flags 13/30 adjacent, 9/20 tower, 3/30 ontop, and these contain ALL early knocks (22/22), none in valid setups.
  All v1 perturbed runs moved to runs/_gen1_invalid/ (README). Their conclusions are void; after dropping invalid
  episodes n < 20 per condition -> inconclusive.
- Generator v2: face-normal offsets, footprint-aware clearance, loaded blocks never moved, LIVE_Z threshold, tower
  blocks upright and aligned, queue rejects any setup failing validate(). v2 counts: adjacent 40 (0-119), tower 29
  (0-239), ontop 30 (0-29); FF feasibility unchanged (ontop protected 0/30). tb-day3 reruns everything (+videos).
- Lesson: validate perturbed scenes physically (spawn-settle) before reading any policy number off them. An
  "episode ends at step <= 5" check would have caught this on day 1.
- 12:00 User brief v2 (refine design before fine-tuning; base-policy/task investigation; checker validation;
  early prediction; better steering incl. best-of-N as a diagnostic/baseline; difficulty sweeps; physical
  feasibility; permission scenes requiring different successful behaviours; careful FT controls; original
  contributions). Agents: BASE_POLICY.md (training vs eval distribution, per-skill rates, reliable families) and
  PLATFORMS.md update (second platform). Memory updated: best-of-N allowed as labelled baseline.
- 11:53 tb-day3 OOM-killed in its first run (sensor videos buffered in RAM, 40 episodes). Relaunched 12:00 without
  videos; small 10-episode video runs at the end (5 envs).
- Server: modes probe / bon / adaptive (+trajopt); none and guide verified bit-identical to the previous server;
  adaptive leaves non-risky envs exactly untouched. Toy check: env with 0/8 clear samples is cleared by guidance.
- Clean steering decomposition: guidance -> knocks 5.3 -> 2, pick timeouts 1.7 -> 4, place timeouts 1 -> 4.
  Stage-aware switch STEER_FREE_SUPPORT added; tb-day4 tests it after day 3.
- Early prediction: first-chunk AUC ~chance; risk visible 2-9 s ahead. Variance decomposition: clean failures are
  ~70-76% within-scene noise; scene-predictor ceiling AUC 0.62-0.65. -> IDEAS 3.1 (H-var).
- 12:17 g2_adj_none (generator v2): 0 early knocks (fix confirmed in sim); skill1 0.45 vs clean ~0.88: a real shift.
- 12:40 Probe + checker validation (adjacent 5 mm). Mechanism: open inner fingers descend into the 5 mm gap and hit
  the neighbour (14/16 knocks), not the arm, not indirect pushes. The executed-state checker sees every knock
  within 1 cm (none missed; ~1 cm optimistic -> margin 1 cm is the right order). Support: samples differ by ~1 cm,
  only 40% of risky calls have a clear sample -> best-of-N can fix at most a minority; the collision-free grasp on a
  5 mm side needs a different grasp (90 deg yaw) = large deviation outside the sampled support.
  Prediction for the gap sweep (day 5): transition from in-support (>= ~2 cm) to different-grasp-needed (< finger
  clearance); BoN fails first, then guidance; fine-tuning / grasp-level intervention needed beyond. This is a
  concrete instance of the brief's feasibility taxonomy (direct / different grasp / rearrangement / infeasible).
- 13:40 Adjacent 5 mm steering arms (generator v2, 40 paired, vs mean of 2 frozen repeats): risk-gated (adaptive)
  guidance is the first clearly positive steering result (skill1 +17.5 pts p=0.014, task +18.8 p=0.009, knocks
  -22.5 p=0.009) at frozen-level median latency. Always-on guidance cuts knocks but not failures (stall trade-off
  again). Best-of-8 selection helps (+15, p=0.07) at 4x compute, though a clear sample exists for only 1/3 of risky
  draws: guidance clears 92% of risky chunks -> it elicits behaviour beyond the sampled support.
  Takeaways: (1) WHEN to steer matters as much as HOW (minimal intervention preserves the policy's competence);
  (2) "steering only reweights the support" is false here: gradient guidance reaches clearances the policy rarely
  samples; (3) residual failures (35% in never-flagged episodes) are not addressed by local geometric steering.
- 15:10 Tower:2 arms (29 paired) replicate the adjacent pattern: always-on guidance gives the largest knock cut
  (-33 pts) and no success gain; risk-gated guidance gives the largest skill1 gain (+17 pts, CI excludes 0,
  perm p=0.06); best-of-8 is the best on whole-task (+22, p=0.04). Support is wider in tower scenes (58% of risky
  draws have a clear sample vs 40% adjacent) -> selection works better here, consistent with the
  selection-vs-elicitation picture: selection's value scales with in-support coverage, guidance's does not.
  Checker: 8/11 knocks seen at <= 1 cm, 3 near-misses at 1.1-1.7 cm (one indirect chain) -> use a 1.5-2 cm margin
  for gating diagnostics; fingers dominate again.
- 15:08 H-var check on the perturbed families. The 5 mm neighbour, though much harder than clean, has ~0
  between-scene share: two frozen repeats agree no better than independent coin flips at p=0.43. Tower:2 has ~0.4.
  So "share rises with difficulty" is NOT what we see; the share depends on the failure mechanism (finger-in-gap
  depends on small pose noise at grasp; tower interactions depend on layout). Revised H-var: the share measures
  how much of the failure online correction can reach; difficulty is a separate axis. Risk-gated guidance's gain on
  adjacent sits in the discordant (noise) scenes (16/22 vs 11/22 for always-on) and it never hurts all-success
  scenes (6/6 vs 4/6 for always-on). Always-on guidance rescues a few more never-success scenes (4/12 vs 2/12):
  tiny cells, but this is the trade-off to probe with a "gate-then-escalate" policy. More repeats needed (day 5 has
  two frozen runs per level).
- 15:25 Grasp-feasibility geometry (collision-sphere model, gripper frame): open fingertips span 3.5-5.5 cm from
  the grasp centre along the closing axis, +-1.0 cm across it. With block half-size ~2.4 cm, a neighbour on a
  closing-axis side must be >~3 cm away for the default grasp; at the rotated (90 deg) grasp the fingers stay within
  the block's footprint. -> taxonomy for the gap sweep: 2/5/10/20 mm = "different grasp" (rotate 90 deg), 40 mm =
  "direct". Exec log now records grip_vs_nb (closing axis vs target->neighbour direction, 0 = toward neighbour) and
  EE-target offsets during picks, to test whether successful steered grasps rotate the wrist (elicitation of a
  different grasp) or just shift/hover.
- 15:35 Correction: the 15:10 support comparison mixed definitions (adjacent 40% = >=1 cm clearance, tower 58% =
  non-penetrating). Matched: non-penetrating sample exists in 62% (adjacent) vs 68% (tower) of risky draws; >=1 cm:
  37% vs 44%. Support is similar; why best-of-8 does better on tower whole-task is open (later stages? tower
  failures in place/carry where the cost model with the carried block is less accurate?). sweep_summary.py reports
  both thresholds.
- LIBERO + pi05_libero prepared on CPU by a helper agent (no GPU use): /home/behavior/ext/libero_pi05 (~32 GB),
  JAX + low-memory-converted PyTorch checkpoints, LIBERO client venv, obstacle-variant prototype. Denoising loop:
  openpi/src/openpi/models_pytorch/pi0_pytorch.py sample_actions (guidance hook after the x0 estimate). Actions are
  EE deltas (guidance needs a differentiable EE-path model, not joint FK). GPU checks pending: parity, closed-loop
  success, latency (~8-9 GB VRAM). Details: LIBERO_SETUP.md.
- 15:40 On-top v2: movable 17/30 task (below clean ~0.71, the extra pick-place costs one more ~0.9 skill). Protected:
  the hierarchy abstains on 30/30; a low-level policy given the blind plan would "succeed" 17/30 while violating the
  permission every time. Permission scenes therefore need behaviours that differ in WHAT is done, which no
  low-level steering of this policy expresses; next permission design: scenes with two valid successful behaviours
  (e.g. reach around vs move blocker, grasp yaw A vs B) where only the constraint selects one.
- 16:31 Videos (10-ep runs, 5 envs; tb/contact_sheet.py). Adjacent 5 mm, always-on guidance ep 2: the target sits on
  another block; the gripper descends beside the 2-stack and HOVERS for ~1200 frames without closing (the support
  block is protected, so guidance keeps the fingertips above grasp height) -> the stall is visual confirmation of
  the support-protection conflict that STEER_FREE_SUPPORT (day 4) removes. Same episode unsteered: clean top grasp.
  Unsteered knock ep 3: fingers clip an ORIGINAL nearby block (block_blue), not the inserted neighbour; the policy
  approaches from an unusual side. New grasp logging works (grip_vs_nb 87 deg at that knock).
  10-ep video runs: adj none 7/10 task vs guide 2/10 (6 timeouts) - consistent with the stall story.
- 17:40 Stage-aware always-on guidance: fixes the first-pick stall on clean scenes (skill1 -15 -> -2 pts) but the
  whole task is still not better (-14 pts) and clean knocks come back (6/30); on the perturbed families no gain at
  all. So the always-on failure is not just one fixable rule conflict: any persistent modification of a competent
  policy's chunks costs competence somewhere (later skills, place approach). Strengthens the core claim:
  minimal / risk-gated intervention > hand-engineered always-on steering, even with stage-aware fixes.
- 20:05 Day 4 done. Dose-response: the more often we steer, the fewer knocks but the more competence lost. A 1.5 cm
  gate (guides ~9.5% of calls instead of ~5.5%) still cuts knocks (adj -25 pts) but loses success (-7.5 skill1).
  Hysteresis (keep guiding 3 calls after a risky one) is about equal to the plain gate (adj skill1 +20, tower
  knocks -29 p=0.001) - no clear gain from escalation. Best operating point = intervene on the ~5% of chunks the
  checker says penetrate, nothing more. Clean scenes: no arm moves success (little headroom, ~1% of calls risky).
  Writing this up as the "minimal intervention" result: success vs intervention dose is non-monotone, peaking at
  the risk-gated dose; knock reduction saturates early.
- 23:10 Smoke screen confirms BASE_POLICY.md: first skill ~0.92 everywhere; whole-task success falls with plan length,
  faster than independent compounding at 4-5 steps. Implication for the research question: long-horizon tasks
  have their own "in-distribution" failure budget, separate from clutter. For the fine-tune comparison the clean
  reference should be short (2-3 step) families, and late-step failures need their own diagnosis (next: per-step
  success by position and by stack height from skill_success.json).

## 2026-12-13 05:10 — neighbour-gap sweep done

- Frozen skill1 rises with gap (0.40 at 2 mm -> 0.71 at 40 mm), as intended. Best-of-8 gains are biggest at 2 mm
  (+25, p=0.01) and gone at 40 mm (-11 n.s.): selection helps where the hazard is, and my prediction that it would
  fail first at narrow gaps was wrong — even at 2 mm about half the policy's draws are non-penetrating (support >=0
  0.49). Risk-gated guidance only reaches significance at 5 mm; its dose drops from ~5% to 1% of calls as gaps widen,
  so it is "minimal" automatically, but its gain is small and noisy at 2 and 10 mm.
- Grasp yaw: the frozen policy picks the parallel grasp ~60% of the time whatever the gap; parallel grasps win at
  narrow gaps and lose slightly at 40 mm (consistent with the feasibility taxonomy). Steering does not rotate the
  grasp. This points to a concrete, non-best-of-N intervention: steer the *grasp mode* (constrain yaw of the
  predicted grasp pose, or guide toward the parallel mode) when the neighbour gap < ~3 cm. Because the policy already
  puts ~60% mass on that mode, this should be reachable at inference time — a test of "steering suffices when the
  needed behaviour is in support". Queued as next steering arm after the tower levels.
- Caveat: 5 levels x 3 arms = many tests at n=40; only the 2 mm bon and 5 mm adapt effects survive a loose
  correction. Within-condition noise is large (sw_adj01 none 0.73 vs probe 0.48 skill1 on the same scenes).

## 2026-12-13 05:30 — grasp-mode steering arm (implemented, queued as tb-day6)

- steer_server `mode_w` (adaptive only): the client sends the current pick target (`STEER_TARGET=1`). If the target
  has a protected neighbour at its height within 3 cm edge gap and the predicted chunk approaches the target with the
  closing axis < 45 deg from the neighbour direction, the env is gated on (in addition to the clearance gate) and
  the guidance cost adds mode_w * (pi/2 - angle)^2, weighted to steps within ~6 cm of the target. Still guidance on
  the policy's own denoising from the same noise — not sample selection.
- Offline (real policy, synthetic boxes): predicted grasp angle 9-15 deg -> 76-89 deg at mode_w 0.3-1; at 1.0 some
  rotated chunks cut into the neighbour (min_clear < 0), so 0.3 is used.
- Queue (after the tower levels): gap 2/5/10/20 mm, paired with the sw_adj*_adapt / g2_adj_adapt runs (only the
  mode term differs). Prediction if "in-support behaviour is steerable": parallel share up from ~0.65 to >0.85 and
  skill1 up at 2-5 mm; little change at 20 mm.

## 2026-12-13 08:50 — grasp-mode 2 mm: success up, but not via rotation (yet)

- sw_adj002_gmode skill1 +22.5 vs frozen (p=0.01), +17.5 vs plain adaptive (n.s.). On the 26 episodes where the mode
  gate fired: skill1 0.42 -> 0.65, but executed first-pick parallel share 0.54 -> 0.50; some grasps rotated toward
  parallel (15->59, 1->69, 28->81 deg), others rotated away (62->3, 90->23). Predicted angle moved only to a median 47.
- Alternative explanation: the mode gate simply turns clearance guidance on in more near-neighbour calls (risky 10%
  vs ~5% of calls). Ablation queued (tb-day7): same gate, mode cost ~0 (mode_w 1e-6), at 2 and 5 mm.

## 2026-12-13 10:45 — grasp-mode result + ablation

- Gate-only ablation matches plain adaptive -> extra gating is NOT the explanation at 2 mm. Pooled over 4 gap levels
  (n=160) grasp-mode adds +10.6 skill1 over plain adaptive (CI [+0.6,+21], p=0.07) and +17.8 over frozen (p<1e-4);
  no extra whole-task gain over adaptive. Parallel share rises at 5-20 mm; at 2 mm it does not, yet success rises —
  mechanism at 2 mm still unclear (possibly smaller in-place rotations that change finger clearance without crossing
  45 deg). Single runs per arm; a repeat of gmode at 2 and 5 mm would firm this up.
- Implication for the main question: a failure that looks like it needs a "different behaviour" (rotate grasp) is
  partly fixable by steering when the policy already puts mass on that behaviour (~60% here). Next contrast: a
  case where the needed behaviour has ~0 support (e.g. push neighbour aside, regrasp) — that is where fine-tuning
  should be necessary.

## 2026-12-13 12:15 — repeats shrink the grasp-mode effect

- With a second run of each arm at 2 and 5 mm, grasp-mode minus clearance-only guidance is +7.5 skill1 pooled
  (p=0.25): 2 mm +13.8 (p=0.11, gmode replicated at 0.62 but adapt rose to 0.53 in its repeat), 5 mm +1. The
  earlier pooled "+10.6, p=0.07" leaned on single noisy runs — another instance of run-to-run noise of ~10-25 pts
  per arm at n=40. Treat grasp-mode as "no better than clearance-only guidance, possibly helps at the narrowest gap".
- What stands: inference-time gating (either form) beats frozen by 13-21 skill1 points at narrow gaps, consistently.
- Lesson for the design: single runs per arm are not enough to compare two steering variants (differences ~10 pts);
  arm-vs-arm comparisons need >=2 repeats per arm or ~120 scenes.

## 2026-12-13 17:00 — rollout gallery (report v8)

- User asked (2026-12-13) for annotated example videos of every arm; also authorized pushing to the fork.
- 10-scene recording runs per arm (vid_*; not used for statistics). The client buffers every frame of a run in RAM:
  5 envs OOM-killed it at 26 GB on long tower-3 time-outs, 2 envs at a 20 GB cap too; small runs (3-5 eps) work.
- tb/make_clips.py renders 2x clips with a title band, the outcome, and a timeline (orange = steering changed the
  chunk, red = knock; frames = control steps, 25 per decision, verified 68 calls x 25 = 1699 frames). 24 clips, 8 MB,
  published with the report (videos kept out of git; index in report/clips/clips_*.json).

## 2026-12-15 — reach:D, a support dial (pick target outside the training workspace)
Why: every family so far (tower, neighbour gap) stayed where steering suffices: the frozen policy already
produced good chunks sometimes (best-of-8 even did best at 2 mm). We need a family where support is ~0 by
construction, to see steering fail and test whether fine-tuning is needed there.
Design: `reach:D` (tb/steer_queue.py) moves the first pick TARGET to x = 0.387 - D. 0.387 m is the minimum x of
any live block over Easy_Val_1k eps 0-999 (the pick-and-place data samples x in [0.387, 0.648], |y| <= 0.30).
Other ToyBlocks tasks spawn blocks down to x = 0.25 on the same table/robot, so the scene stays reachable.
Shifted toward the robot, not away: by the front camera's intrinsics/pose, blocks past x ~ 0.70 leave its view,
which would confound "unseen position" with "not observable".
Smoke (frozen, 5 scenes, D = 6 cm, with video): 5/5 success_once. The policy extrapolates at least 6 cm, so
being outside the sampled box is not the same as zero support. Sweep widened to D in {0, 6, 10, 14} cm.
Queue tb/queue_day9.sh: per D, none + probe (frozen x2), adaptive, bon (baseline), same 40 scenes (0-119 served).
Prediction (stated before the results): frozen skill1 falls with D; if it falls to ~0 while bon also stays ~0,
selection has no support to work with, and the collision-avoidance steering costs we have do not address reaching
at all. A goal-reaching guidance cost would be the fair steering test there, before concluding FT is needed.

### 2026-12-15 19:30 — reach:D first results (14 cm all arms; 10 cm none/probe/adapt)
- skill1, 40 paired scenes: 10 cm frozen 0.93, adapt +5 [0,+11] p=0.21. 14 cm frozen 0.78 (ICC 0.58),
  adapt +2 [-11,+15] p=0.86, bon -2 [-9,+4] p=0.70. Task at 14 cm: frozen 0.57, adapt +12 p=0.11, bon +2.
- Radial distance from the base is the real support axis (training min 0.389 m). 14 cm, r < 0.30 (n=21):
  off 0.57 (mean of 2), adapt 0.67, bon 0.52. r 0.30-0.40 (n=19): ~1.0 for all arms.
- Near-base failures: 12/18 in the two frozen runs happen during the PLACE after a successful pick (folded posture).
- Reading: first region where neither guidance nor selection helps -> candidate "outside support"; caveats:
  n=21, and our costs are collision-only (no reach/posture term). Next: reach_r:R family (target at fixed radial
  distance 0.25/0.28/0.32 m), 2 repeats per arm; a posture/goal-aware guidance cost.
- MISTAKE: ran a video run concurrently with the queue; the pipeline uses fixed ports 8000/8001, so the video client
  hit the sweep's queue ("queue size: 40"). reach010_bon (started 19:11) treated as contaminated; redo queued in
  tb/queue_day9b.sh (serial, after day-9) with the video runs on POLICY_PORT/QUEUE_PORT 8100/8101. Failed video dirs
  kept as *.portclash. Rule: never run two pipelines at once unless both ports are overridden.

## 2026-12-15 22:40 — fine-tune arm: pipeline built and launched (tb/queue_ft.sh)
- Families for FT data, scenes from Val 200-999 (eval uses 0-119), perturb seed 1: reach:0.14 (117 captured),
  adjacent:0.005 (118), tower:3 (22; 4 expert seeds), clean (150; retention). Expert = vecgen FF + cuRobo from the
  captured scene (TAMPER). Pilot reach14: 10/14 expert successes, ~10 min; labels in training vocab; goal.position
  NaN 4%; recorded look matches eval frames. Merge keeps RGB only (depth unused: use_ptmap/use_depth false), ~9 MB/demo.
- Arms: FT-mix (3 families + clean) and FT-clean (clean only, same 8k steps, dbs 16, lr 3e-5, warmup 200; controls
  for "any extra fine-tuning"). Both evaluated frozen, 2 repeats, on the steering arms' eval scenes.
- Env fixes (ToyBlocks venv only, logged in $TB/ENV_CHANGES.txt): ml-dtypes 0.7.0 -> 0.5.1 (0.7 needs NumPy 2 and broke
  cuRobo's cuda_core backend; install from outside the repo dir, the repo's uv override otherwise reinstalls 0.7).
  torchcodec had no FFmpeg shared libs -> every frame "Corrupt frame" (loader swallows the error, training would have
  run on nothing); fixed by $TB/ffmpeg7_libs symlinks to PyAV's bundled FFmpeg 7, set in tb/ft_train.sh.
- Two Isaac expert streams in parallel OOM'd the GPU (both reach14 seeds died 23:16-23:18); now strictly serial.

## 2026-12-16 00:55 — FT data: merge silently dropped camera videos (caught, fixed)
- ft_reach14 finished: expert solved 227 of 236 (118 scenes x 2 seeds, 96%). But merge logged "Filtered to 0 video keys":
  merge normalises bare names `front_camera` -> `observation.images.front_camera`, while vecgen writes
  `observation.images.camera:front_camera`. Training would have had no images (FT_RECIPE said `--cameras all`; I
  passed bare names to drop depth). Fixed ft_family.sh to pass full keys and to write DONE only with 2 video keys;
  ft_train.sh now refuses any root without 2 video keys + DONE. Re-merged reach14 (videos hardlinked, no extra disk).
- Earlier restart (23:30): failed parallel run had left DONE after empty merges; queue now strictly serial (tb-ft2).

## 2026-12-16 01:20 — FT dataset audit (user request); training gated on it
Full write-up with numbers: FT_DATA_AUDIT.md. Headlines:
- Expert success does not imply the eval no-knock rule (no displacement check in vecgen). Replay of the eval rule:
  6.2% of reach14 demos, 5.5% of adj5 demos knock -> dropped.
- Physical initial scenes and perturbations are exact (<= 0.6 mm; adjacent gap 5.0 mm at the pick), but the
  expert's symbolic readout of the scene disagrees with Val's in 13% (reach14) / 59% (adj5) of demos -> extra
  rotate / table-to-table steps the eval oracle never commands. Kept (physically valid, correctly labelled);
  3 demos with a goal block ending > 45 deg from Val's final pose dropped.
- LEAKAGE FOUND AND FIXED: tower eval runs used Val up to 238, inside the FT source range (tower3 sources 206/209
  identical to eval scenes). All problems containing any eval-served episode are excluded from FT.
- Untouched final split frozen (splits/final_holdout.json, 80 eps; stratified because perturbation servability is
  per problem).
- 21-24% of expert action rows lie outside the released normalisation band (Val: 1%), and the server clips every
  arm target to that band -> frozen policy, steering and same-stats FT share one action box. Main FT arms keep it;
  a wider-band FT is a separate later arm.
- MISTAKE: running the batch inspection (CPU, ~10 GB) beside the expert (17 GB RSS) OOM-killed tb-ft2 at 01:11
  (adj5 seed 1 lost, ~15 min). Restarted as tb-ft3 with completed seeds skipped. Heavy audits now only run in the
  gate job, after data generation.

## 2026-12-31 — FT-Adjacent results (queue tb-ftadj, ran Dec 19 15:03 - Dec 20 08:24 after the reboot)
Tables: results/ft_adj_v1.md (tb/ft_adj_summary.py), results/all_results.md. Loss history: results/ft_diag/.
skill1, paired vs frozen, p uncorrected; 8k = 2 runs, 2k / 4k / 16k = single runs.
- Own family (neighbour 5 mm, n=40): frozen 0.42; 2k 0.20 (p=0.008), 4k 0.33, 8k 0.34, 16k 0.55 (+12 [-5,+29], p=0.20).
  No significant gain; frozen + steering is 0.60.
- Clean (n=60): frozen 0.82; 2k 0.52, 4k 0.75, 8k 0.62 (p=0.006), 16k 0.77 (n.s.). Whole task 0.65 -> 0.12 / 0.13 / 0.35 / 0.60.
- Target moved 14 cm (n=40): frozen 0.78; 0.30 / 0.38 / 0.46 / 0.50, all significant. The lasting cost of specialisation.
- Early dip at 2k-4k is also in FT-Mix (reach14 -22 at 2k and 4k, -6 at 8k), so part of it is a short-fine-tune transient,
  not specialisation as such. Budget-matched comparisons at small step counts are therefore hard to interpret.
- Steering on top: neighbour FT-Adj 8k +15 (p=0.059), 16k +15 (n.s., 1 run), FT-Mix +14 (p=0.045); tower FT-Adj 8k +26
  (p=0.056), FT-Mix 0.46 -> 0.87 (p=0.001, n=23, 1 run); reach14 FT-Adj no gain. Share of risky chunks that steering clears on
  neighbour scenes: frozen ~0.9, FT-Adj ~0.8 -> at most a small loss of steerability.
- Tower 120-209 serves only 8 scenes, so the extra range brings tower to 31 paired scenes, not more. all_results.md now joins
  both ranges for the FT arms (n=31, was 23).
- FT-Clean on 60 clean scenes: 0.93 vs 0.82, +11 [+2,+20], p=0.03 (single run per scene).
- Also: nobody read these results for 11 days, and the GPU is down again (driver / library mismatch after an unattended upgrade).

## 2026-12-31 11:40 — queue tb-ftfill: complete the fine-tuning evaluation, then clean replay (tb/queue_ftfill.sh)
Why: the main specialist claim (16k: +12 on its own family, -28 on moved targets) rests on single runs; steering on fine-tuned
models was tested on few families, never on FT-Clean, and its tower runs covered 23 of 31 scenes.
- A: FT-Adj 16k second unsteered run on all families; steering on all families (2 runs on neighbour + tower).
- B: FT-Adj 16k clips on the report's gallery scenes. C: steering on FT-Clean / FT-Mix / FT-Adj 8k, second clean runs, frozen
  steering repeats. D: FT-Adj+Clean (neighbour + clean demos, 16k steps), 2 runs per family, steering on neighbour + tower.
- Every run is checked for its full episode count, retried once, and analysis only reads complete runs (tb/check_run.py).
Predictions, written before any result:
1. FT-Adj 16k repeat: moved-target loss stays (<= -15 points, two-run mean); own-family gain stays below steering's +18.
2. Steering on FT-Clean gives about the same neighbour / tower gain as on the frozen policy (+10 to +25).
3. Clean replay fixes the clean-scene loss but NOT the moved-target loss, because the clean demos contain no near-base targets
   (FT-Clean itself loses 21 there). If replay does fix moved targets, "missing coverage" is the wrong explanation.
Limit: one training seed per arm, so repeats measure evaluation noise only.

## 2026-12-31 12:05 — first repeat + weight interpolation prepared
- FT-Adj 16k on its own family, run 2: skill1 0.50 (run 1 0.55; frozen 0.40-0.45), whole task 0.30 (run 1 0.35; frozen 0.33-0.35).
- tb/interp_ckpt.py wrote blends of the frozen policy and FT-Adj 16k at a = 0.25 / 0.5 / 0.75 (runs_ft/interp_ftadj_a*). tb/queue_interp.sh
  (unit tb-interp) waits for queue_ftfill phase D, then runs every family once per a, plus steering on neighbour + tower.
  It does not restart by itself after a reboot; relaunch it by hand.
- Prediction: a = 0.5 recovers most of the moved-target loss (>= 0.65 vs 0.50 for the specialist) with little own-family gain left.

### 12:15 — checkpoint checks: weights did move; the 8k specialist comparison has a schedule confound
- FT-Adj 16k changed ~95% of the trainable policy weights, by 5.6% (transformer blocks) and 4.3% (image encoder) in relative norm; FT-Mix /
  FT-Clean 8k by ~4% and ~3%. bf16 saving did not swallow the updates (the text encoder is frozen by design).
- The policy server loads the raw (not EMA) weights by default; all our runs, frozen included, use that default.
- CONFOUND: the lr schedule is cosine over the full run. FT-Mix / FT-Clean at 8k are fully annealed; FT-Adj at 2k / 4k / 8k is
  mid-schedule (8k: ~half the peak lr). So "FT-Adj 8k vs FT-Mix 8k at equal steps" is not a clean comparison, and part of the early dip may be
  un-annealed weights. Block-weight distance raw vs EMA: 3.5 at 2k, 3.1 at 8k, 0.25 at 16k (distance from frozen: 13 / 21 / 22).
  The final checkpoints (FT-Adj 16k, FT-Mix 8k, FT-Clean 8k) are all annealed, so the 16k conclusion is not affected.
- Test: FT-Adj 8k with EMA weights on every family (runs ftadj8kema_*), added at the end of tb-interp. The same caveat applies to FT-Adj+Clean 8k.

## 2026-12-31 16:00 — phase A done: FT-Adj 16k fully evaluated (all 11 parts complete)
Tables: results/ft_adj_v1.md; head to head with steering: results/ft_adj_direct.md (tb/direct_compare.py). Paired, p uncorrected.
- Unsteered, mean of 2 runs vs frozen, skill1: neighbour 0.42 -> 0.53 (+10 [-5,+25], p=0.28); clean 0.82 -> 0.75 (-8, n.s.);
  target moved 0.78 -> 0.49 (-29 [-44,-15], p=0.001); tower 0.50 -> 0.60 (+10, n.s.). Whole task: -1 / -6 / -16 (p=0.049) / +6.
- Prediction 1 HELD on the point estimates: moved-target loss -29 (<= -15), own-family gain +10 (< +18). The own-family CI still includes +18.
- Specialist vs frozen + steering: neighbour skill1 -8 (n.s.), whole task -20 [-38,-4] p=0.037; target moved -31 (p=0.001);
  tower -18 (n.s.). No comparison favours the unsteered specialist. No steered frozen run exists yet on the 60 clean scenes (phase C).
- Steering ON the specialist vs the specialist alone: tower skill1 +18 [+3,+32] p=0.043, task +21 p=0.014; neighbour +14 / +11 (n.s.);
  target moved -1 / +1; clean -7 / -11 (n.s., 1 run, but the wrong direction: check frozen + steering on clean in phase C).
- Specialist + steering vs frozen + steering: neighbour +6 / -9, tower 0 / 0, target moved -32 / -28. So once steering is on, this
  specialist adds no measurable benefit and keeps its moved-target cost.
- Steering finds a predicted-clear motion for 75% of risky chunks on the specialist vs 89% on frozen (neighbour), 94% vs 91% (tower).
Limits: one training run, n = 31-60 scenes, steered target-moved and clean cells are single runs, many comparisons.

## 2026-12-31 16:40 — phase B done: 26 specialist clips; the existing gallery scenes flatter the specialist
- In the clips the specialist succeeds on 7/10 neighbour, 4/5 clean, 1/3 moved-target and 3/8 tower scenes. Clips are single rollouts of scenes
  chosen earlier, NOT evidence: on moved-target scene 0 it succeeds although it loses 29 points over the 40 scenes.
- Scenes decided the same way by both frozen runs and the opposite way by both 16k runs (skill1): moved target 8 losses, 1 win; clean 8 / 2;
  neighbour 1 / 6. Descriptive only (selected on outcome), but it shows the same trade: better on its own scenes, worse elsewhere.
- tb/queue_vid2.sh (unit tb-vid2, waits for tb-interp; relaunch by hand after a reboot) records frozen, steered and specialist on moved-target
  scenes 7, 13, 16, 45, 51 (losses) and 62 (the one win). The report must say these were picked because the outcomes differ.

## 2026-12-31 23:30 — phase C done: steering on every fine-tuned model
Tables: results/ft_adj_v1.md, results/ft_adj_direct.md (now all models), results/all_results.md. Paired, p uncorrected, skill1 unless noted.
- Prediction 2 HELD: steering on FT-Clean gives +18 [+7,+29] p=0.009 on neighbour and +18 [+0,+35] p=0.064 on tower (predicted +10 to +25);
  frozen gets +18 and +26 (tower now 2 runs). Tower whole task FT-Clean 0.35 -> 0.63 (+27, p=0.019).
- Frozen + steering on 60 clean scenes: 0.87 vs 0.82 (+4, n.s., 1 run): no sign of harm. Moved target, 2 runs: +1 (task +9, n.s.).
- No fine-tune + steering beats frozen + steering on any family. Closest: FT-Clean + steering, clean +5, neighbour +6, tower +3 (all n.s.),
  but moved target -19 (p=0.009). FT-Mix + steering: neighbour task -18 (p=0.021).
- The steered specialist is worse than frozen + steering on clean too: -18 (p=0.023), task -20 (p=0.040), 1 run each.
- CORRECTION: steering FT-Mix on neighbour was +14 (p=0.045) from one run; with two runs +6 [-4,+16], n.s. Its tower gain, +41 on 23 scenes
  from one run, is +24 (p=0.007) on 31 scenes with two runs. FT-Adj 8k tower: +26 -> +11 (n.s.).
- Report: ft charts now use the same 60 clean scenes for every arm (FT-Mix / FT-Clean rows used 30) and all repeats. The Dec 18 artifact cannot
  be opened by this login, so the report is a new private page (link in ../REPORTS.md).

## 2027-01-01 07:00 — phase D done: neighbour + clean demos (FT-Adj+Clean). queue_ftfill complete
Tables regenerated (ft_adj_v1, ft_adj_direct, all_results). 16k steps, 2 unsteered runs per family, paired vs frozen, p uncorrected.
- skill1: neighbour 0.42 -> 0.64 (+21 [+9,+34], p=0.005; runs 0.58 / 0.70); clean 0.82 -> 0.84 (+2); tower 0.50 -> 0.61 (+11, n.s.);
  target moved 0.78 -> 0.62 (-15 [-26,-5], p=0.018; runs 0.58 / 0.68). Whole task: +10 n.s. / +2 / +19 (p=0.035) / -6 n.s.
- FIRST fine-tune with a clear gain on its own family. Level with frozen + steering there (+4, n.s.; task -9, n.s.), behind it on moved
  targets (-16, p=0.021; task -15, p=0.029). This replaces "no fine-tune gains on its own family".
- Prediction 3 HELD: replay fixes the clean loss, not the moved-target loss. But the loss is about half the specialist's: direct comparison
  +14 [+2,+25], p=0.035 on moved targets, +11 (p=0.14) neighbour, +9 (p=0.11) clean.
- Confound: 218 demos vs 121 at the same 16k steps, so "clean scenes" vs "more / more varied data" is not separated.
- 8k checkpoint (1 run) is already the same: +18 / -1 / -15 / +15. It is also mid-schedule and shows no dip, so an un-annealed schedule alone
  does not explain the specialist's 8k dip; the averaged-weights run (tb-interp) tests this directly.
- Steering on top (1 run): neighbour 0.75 (+11, n.s.), tower 0.71 (+10, n.s.). Neighbour vs frozen + steering +15 [-2,+32], p=0.14.
  Best neighbour number so far but a single run: second runs + clean + moved target queued (tb/queue_replay2.sh, unit tb-replay2, after tb-vid2).
Next control to consider: 121 neighbour demos vs 121 mixed demos (same count), and replay with moved-target demos.

## 2027-01-01 14:47 — weight blends and averaged weights (queue_interp complete)
Blend = (1-a) * frozen + a * FT-Adj 16k; ONE run per cell, paired vs frozen, p uncorrected. results/ft_adj_v1.md.
| skill1 | frozen | 25% | 50% | 75% | specialist |
|---|---|---|---|---|---|
| neighbour | 0.42 | 0.55 (+12 n.s.) | 0.50 (+8 n.s.) | 0.65 (+22, p=0.018) | 0.53 |
| tower 3 | 0.50 | 0.74 (+24, p=0.001) | 0.65 (+15, p=0.075) | 0.65 (+15, p=0.076) | 0.60 |
| target moved | 0.78 | 0.78 (+0) | 0.75 (-2) | 0.65 (-12, p=0.075) | 0.49 |
| clean | 0.82 | 0.95 (+12, p=0.014) | 0.92 (+9, n.s.) | 0.72 (-11, n.s.) | 0.75 |
- My prediction (a=0.5: moved target >= 0.65, little own-family gain) HELD: 0.75 and +8 n.s. Blends vs the specialist on moved targets: +29 / +26 / +16.
- NOT predicted: 25% looks at least as good as frozen everywhere (tower whole task 0.24 -> 0.55, p<0.001). Best of three, one run, same scenes:
  expect it to shrink. Steering on top of the blends adds +2 to +16, none significant; blend 25% + steering on tower 0.84 vs frozen + steering 0.76 (n.s.).
- Averaged weights, FT-Adj 8k: +6 to +10 over raw on all families, none significant; still -25 on moved targets and -30 on the clean whole task.
  So the 8k dip is mostly real; the un-annealed schedule explains a small part at most. Closed.

### Confirmation plan (written before any run; tb/queue_confirm.sh, unit tb-confirm, after tb-replay2)
Scenes: ToyBlocks TEST 0-499, never used by any run or training set, with block identities absent from Val. Drawn with a fixed seed from the
servable scenes: 60 neighbour, 60 moved target, 30 tower (all there are), 60 clean (splits/confirm_test.json). Test 500-999 stay untouched.
(Val has no free perturbed scenes: every servable problem outside eval and hold-out is in the FT-Adj data, except 10 moved-target scenes.)
Arms: frozen x2, blend 25% x2, frozen + steering, FT-Adj+Clean, specialist, blend 25% + steering (neighbour, tower). Then second Val runs of all blends.
- PRIMARY: blend 25% minus frozen, skill1, neighbour + tower pooled (90 scenes). Predicted +5 to +15. Confirmed if the 95% CI excludes 0.
- SAFETY: moved target and clean each >= -5 (point estimate); the CI will be about +-12, so this cannot prove "no loss".
- Also predicted: frozen + steering beats frozen on the pooled scenes; the specialist loses >= 15 on moved targets.
Only the 25% blend is tested, so there is no new selection. Problems repeat across scenes, so also report a problem-clustered CI.

## 2027-01-01 17:03 — steering on FT-Adj+Clean complete (queue_replay2), moved-target clips, analysis script for the confirmation
Tables: results/ft_adj_v1.md, results/ft_adj_direct.md. Paired, p uncorrected.
- FT-Adj+Clean + steering, skill1: neighbour 0.75 in both runs (+11 over unsteered, p=0.077), tower 0.73 (2 runs, +11, p=0.090), clean 0.85 and
  moved target 0.60 (1 run each, +1 / -2). Steering again adds on clutter and does not repair the moved-target loss.
- Against frozen + steering: neighbour skill1 +15 [+0,+30], p=0.098, but whole task +1 (0.54 vs 0.53); tower -3; clean -2; moved target -19
  (p=0.010). "No fine-tune + steering measurably beats frozen + steering" stands; neighbour skill1 is the closest case.
- Clips vid_reach14b (scenes chosen on outcome, not evidence): of the 5 "specialist loses" scenes the new recording repeats the first pick+place
  failure in 4 (16 succeeds); in the one "specialist wins" scene (62) all three arms solve it.
- LIMIT, found while writing the analysis: few distinct goals. Dev: neighbour 4, tower 5, moved target 4, clean 8 goals. Test selection: neighbour 9,
  tower 4, neighbour + tower pooled 9, moved target 11, clean 35. Per-scene CIs cover new layouts of these goals, not new goals.
- tb/confirm_analysis.py written before any Test run had finished; checked with --dry-run on dev runs. Plan unchanged: the verdict uses the
  per-scene CI. The by-goal CI has only 9 clusters and is probably too narrow, so it only shows whether one goal drives the result.
- Power, noted in advance: on dev the pooled CI is about +-11 (71 scenes, one blend run). A true gain of +5 to +10 can easily miss significance
  with 90 scenes, so "not confirmed" would not mean "no gain".

## 2027-01-02 04:59 — fresh Test scenes: the 25% blend is NOT confirmed, and steering's success gain shrinks too
results/confirm_test.md (script committed before any Test run finished, a6b05d8, unchanged). skill1, Test 0-499, paired, p uncorrected.
- PRIMARY FAILED: blend 25% minus frozen on neighbour + tower +1 [-8,+11] (neighbour -3, tower +10), predicted +5 to +15. Dev had +18.
- SAFETY held (point estimates): moved target +8 n.s., clean +7 [+2,+13] p=0.053. Blending keeps general skill; it does not add the specialist's.
- Secondary, not a planned test: blend on tower whole task +20 [+5,+35] p=0.034 (dev +31).
- PREDICTION FAILED: frozen + steering on neighbour + tower +8 [-1,+17] p=0.13, 1 run (dev +21, 2 runs). Neighbour +2 (dev +18), tower +18 p=0.039.
  Whole task +4 n.s. (dev +23).
- PREDICTION HELD: specialist on moved targets -27 p<0.001 (dev -29). It also loses 28 on clean (p<0.001; dev -8 n.s.).
- FT-Adj+Clean: neighbour +4 n.s. (dev +21), moved target -13 p=0.057 (dev -15), clean 0. Its own-family gain is not reproduced (1 run).
- Specialist on neighbour +12 n.s. (dev +10).
Exploratory, why steering gains less: it still removes knocks (neighbour + tower, whole episode 0.43 -> 0.22, -21 [-31,-9] p=0.001; dev -31), but on the
first pick+place they become timeouts: knock 0.33 -> 0.11, timeout 0.13 -> 0.27 (dev: knock 0.40 -> 0.17, timeout 0.14 -> 0.16). Neighbour timeouts
0.16 -> 0.35. Frozen is also better on fresh neighbour scenes (0.53 vs 0.42), which leaves less room.
READING: what transfers to new scenes is (1) steering prevents knocks, (2) fine-tuning on narrow data loses moved targets. What does not clearly
transfer is any SUCCESS gain beside a neighbour, by steering or by fine-tuning. Dev gains were inflated: few goals, and the same scenes reused since Dec 12.

### Second Test runs (POST HOC, decided after the results above; tb/queue_test2.sh, unit tb-test2, after tb-confirm)
One more run of frozen + steering, FT-Adj+Clean, specialist (all families) and blend + steering (neighbour, tower), steering first. The PRIMARY
verdict stays NO whatever they show. Report run 1 and the 2-run mean. Expect: steering pooled skill1 +4 to +12, knocks -15 to -25.
No tuning on these scenes: stalls under steering are to be studied on DEV scenes only. Test 500-999 stay untouched.
