# ROADMAP — When is steering enough? (steer vs fine-tune)

Branch `research/steer-vs-ft`. Background: RESEARCH_PROPOSAL.md (lab draft). Platform survey: PLATFORMS.md.
Literature: LITERATURE.md. Ideas: IDEAS.md. Lab log: RESEARCH_LOG.md. Numbers: RESULTS.md. Now: STATUS.md.

## Objective (working version)
Given a frozen competent policy and a new constraint, measure which intervention level recovers performance
(select / guide / re-sequence / train), and test whether cheap probes of the policy's **support** at saved states
predict that level before any demonstrations are collected.

## Platform decision (2026-12-11)
ToyBlocks (Isaac Lab 2.3.2 / Isaac Sim 5.1) + released ManiFlow-TB (322.5M flow-matching policy, oracle HL plans,
target heatmap, absolute joint-target chunks). Reasons: competent released policy we did not train, plain Euler
sampler (easy cost guidance), cuRobo expert + TAMPER for specialist demos, built-in "non-goal block moved =
collision" metric, PDDL success. Fallback: LIBERO + pi05_libero. Transfer: BEHAVIOR (existing infra).

## Milestones
- [x] M0 Install ToyBlocks (ext/toyblocks, own uv venv), ManiFlow-TB weights, FK validated (4 um vs recorded poses).
- [ ] M1 Gate A: reproduce official eval on a small Easy-val sample; then single-skill (stack) clear layouts with
      oracle plan; target >= 24/30. Measure VRAM, wall time, collision rate.
- [ ] M2 Steering stack: server subclass with cost-gradient guidance in the Euler loop (+ chunk trajectory
      optimization variant), client hook sending block poses + protected mask, FK sphere-vs-box clearance cost.
      No best-of-N (user: not steering). Frozen samples only as a support diagnostic.
- [ ] M3 Pilot on in-distribution collisions (released model, Easy val): frozen vs guided vs trajectory-optimized vs heatmap/subgoal.
- [ ] M4 Constraint dial scenes: blocker placed along the approach path -> adjacent -> on top of the target;
      protected vs movable; tight-grasp variants. Paired layouts.
- [ ] M5 Support probe (diagnostic): fraction of frozen samples in F at saved states, and the guidance push needed
      to enter F; does it predict which steering level works?
- [ ] M6 Hierarchical arm: relocate a movable blocker with existing skills (oracle HL edit), verify, continue.
- [ ] M7 Specialist: cuRobo demos on the shifted family (50 -> 200), fine-tune ManiFlow; replay variant; retention
      on clean Easy val + responsiveness (permission reversal).
- [ ] M8 Decision rule: calibrate on some families, predict on held-out families, compare with all arms.

## Queue (GPU, in order)
1. (running, other study) BEHAVIOR forgetting test -> ends ~04:00 Dec 12. franka-rest deferred.
2. M1 gate runs.
3. M3 pilot.

---
## ROADMAP v2 (2026-12-12, after user brief v2 + corrected day-2 analysis)

### What we now know that changes the plan
- Base policy: ManiFlow-TB was trained on 3-block stacking goals in 4-10-block scenes (Easy/Medium/Hard train
  sets, UNVERIFIED exact mix). Easy Val is IN distribution; Easy Test = unseen block identities (generalisation
  axis for retention). No stronger released LL checkpoint. (BASE_POLICY.md)
- Per-skill success ~0.92, flat over sequence position; whole-task success = product of per-step rates
  (0.65 predicted vs 0.675 observed). => the reliable unit is the SKILL, not the task; no multi-step family is
  >= 90% clean. Our Val 0-29 = only 4 goals (effective n << 30).
- Clean failures are mostly within-scene noise (24-30% of variance between scenes; scene-predictor ceiling AUC
  ~0.63). First-chunk risk is uninformative; risk visible ~2-9 s ahead.
- Guidance trades knocks for stalls on clean scenes (cost forbids grasp contact geometry).

### Design decisions
1. Primary metric = outcome of the PERTURBED SKILL (first pick-and-place: clean pick + clean place, no knock), with
   whole-task success secondary. Removes compounding noise from unrelated steps; baseline ~0.85-0.9.
2. Splits by GOAL (PDDL problem), not episode: dev = Val goals used so far + sweep episodes; held-out = remaining
   Val goals; unseen-block test = Easy Test. Fine-tune data only from Easy Val 200-999 goals not in dev/held-out
   (re-check goal overlap before generating), never from evaluation goals.
3. Every condition: >= 2 frozen repeats (none + probe) -> variance decomposition and noise floor per condition.
4. Base policy: keep the released checkpoint frozen (no base retraining needed: it is a competent multitask
   policy on its own training distribution; its ceiling is per-skill ~0.92). Base-policy training would only be
   revisited if the smoke screen shows systematic weaknesses we cannot work around.
5. Second platform: LIBERO + pi0.5 (LeRobot/openpi; pi0.5 LoRA measured 17.8 GB on our 3090), plus X-VLA /
   Cosmos Policy for an architecture axis (PLATFORMS.md update). Start after the ToyBlocks sweep gives a first
   H-var answer, so the second platform tests a specific prediction rather than repeating exploration.

### Priority queue (information per GPU-hour)
- [running] day 3: v2 perturbed conditions (adjacent 40 / tower 29 / ontop 30) x {none, probe, guide, adaptive,
  bon} + protected rung + 10-episode video runs.
- [queued] day 4: stage-aware guidance (support release) on clean / adjacent / tower; clean adaptive / probe / bon.
- [queued] day 5: smoke screen (256 eps, 100 goals, probe) + difficulty sweep (gap 2-40 mm, tower 1-3), 2 frozen
  repeats each.
- [next, CPU] checker validation from exec.jsonl (executed clearance vs real displacement: false negatives,
  finger vs carried-block vs arm, indirect pushes); support analysis from probe logs (regimes a/b/c, IDEAS 3.3);
  variance decomposition per sweep level (H-var).
- [next] steering arms on the sweep (best of guide / adaptive / stage-aware) -> intervention effectiveness vs
  difficulty; expert feasibility per scene via the cuRobo expert (TAMPER capture -> vecgen) to label scenes:
  direct / different grasp / rearrangement / infeasible / unresolved.
- [then] fine-tune comparisons with controls (FT_RECIPE.md): clean-only FT, clutter FT, clutter FT + clean replay,
  budgets, checkpoints; evaluate clean (dev, held-out goals, unseen blocks), trained clutter, held-out clutter
  levels, steering response after FT (ceiling-adjusted).
- [then] permission scenes with two SUCCESSFUL behaviours (move the tower vs route around it; rearrange-and-
  restore) -> compares hierarchy vs steering on identical scenes.

## User note 2026-12-16 (for the FT-results report)
- Run the fine-tuned models on exactly the scenes already used for the frozen/steering arms (the queued evals do this:
  same families, same episodes 0-119 / clean 0-29, same seeds) **and record videos of the gallery scenes** so the
  FT clip sits side by side with the frozen / adaptive / best-of-8 clips of the same scene.
- Every clip in the report must say what the robot is supposed to do: the intended task (goal), the current
  HL step / language instruction the policy is given, and relevant context (perturbation family + size, scene id).
