# When is steering enough?

Research proposal / Stanford Vision and Learning Lab / December 2026 (preliminary; written with mentors Wensi and
Yiqing). Saved here verbatim in substance from the user's message of 2026-12-11. Background context: the methodology,
setup, hypotheses and hypothetical results are open to revision.

A robot can stack a blue block on a yellow one. Put a fragile object beside the blue block and it clips the object.
Stack the obstacle on the target and the usual top grasp becomes impossible. In the first scene, changing the reach
might suffice. In the second, the robot may need permission to move something else first.

**Research question.** Given a competent policy and a new constraint, can a small set of tests predict whether to
change the trajectory, change the sequence of skills, or collect demonstrations and update the policy?

## The experiment in one scene
Keep the target and destination fixed. Move a third block from outside the reach to the approach path and finally
directly on top of the target. Specify which objects may move through a separate scene annotation. Replay identical
layouts with the permission changed. If moving the blocker is forbidden and there is no feasible route, the
appropriate response is to stop and request help.

| Scene | What the robot must do | What it tests |
|---|---|---|
| Clear table | Stack blue on yellow and release. | Baseline competence |
| Protected blocker | Reach around or above it without contact. | Trajectory steering |
| Movable blocker | Relocate it to a permitted spot, then stack. | Skill sequencing |
| Protected, blocked | Try valid alternatives, then abstain if infeasible. | Constraint compliance |
| Tight grasp | Execute a feasible grasp outside its usual approach. | Value of new training |

## What we aim to establish
1. Identify tasks for which a frozen policy plus an explicit objective matches a specialist trained on clutter.
2. Predict failures of local steering before spending a large demonstration budget.
3. Measure whether specialization changes earlier skills and responsiveness to updated instructions.

A clear objective is only one requirement. The controller also needs a way to evaluate candidate actions and a way
to generate useful alternatives within its time limit. A perfect collision cost cannot make a fixed grasp fit
through a gap.

**Scope.** Visible target, known goal, static objects first. Transfer applications: shelf retrieval around fragile
items; clearing a workspace before placing an object. Hidden targets = separate search study.

## Prior work (proposal's reading)
- **Steering an existing policy.** VLS: grounded 3D keypoints + stage-specific rewards -> gradients that guide action
  generation; motivation already includes obstacles and mild clutter, so reproducing avoidance alone adds little.
  Compare a VLS-style controller with a planner that can deliberately move an obstruction, same scene info.
  ReKep: keypoint relations, optimizes subgoals and paths. RegiSteer: test-time steering through internal policy
  representations incl. spatial restrictions. -> direct planning baseline; distinguish specifying a constraint from
  implementing it.
- **Changing the plan.** ReStruct revises task structure with a fixed low-level controller. Mechanical Search:
  multi-step retrieval under occlusion. Rearrangement is established; our test keeps the target visible and varies
  whether contact with a blocker is permitted, separating search from physical access. ReSteer: policies capable of
  two tasks can struggle to switch between them -> replay saved mid-reach states with a changed constraint.
- **What specialization can cost.** Breaking Lock-In: fixation on demonstrated objects/locations after low-data
  post-training. Self-Demonstrated Generative Control: better execution can coexist with worse instruction following;
  rehearsal with self-generated data. RETAIN: interpolate specialist and base weights. Continual VLA learning: strong
  retention with replay; "Near-Zero Forgetting Is Not Enough": robustness can still deteriorate on shifted scenes.
  -> replay-trained specialist; evaluate familiar and shifted old tasks.
- **Candidate contribution.** Predict the least costly intervention that works on unseen layouts, then test the
  prediction against every alternative. Novelty depends on this comparison and its generalization.

## Platform
- **ToyBlocks + released ManiFlow** (primary). ManiFlow uses camera images, robot state, skill name and a target
  heatmap; 322.5M params; trained on simulated three-block tasks. Keep three blocks in the main test (do not confound
  clutter with object count). Model card: 54-59% success over four runs of 128 held-out tasks with oracle high-level
  plans and a 194 s limit; much poorer at 30 s. Measure simple pick/stack locally before interpreting clutter failures.
- pi0.5 / DROID: external validation if a compatible Franka setup exists (verify cameras, normalization, control rate,
  action mapping). DROID is real-world: no resettable sim benchmark.
- Existing BEHAVIOR runs: transfer to a visible retrieval/placement task; label task-adapted checkpoints separately.
- **Frozen** = zero new weight updates on our target clutter distribution; disclose earlier domain training.
- **First gate:** reproduce ToyBlocks eval on a small sample; inspect action decoding, gripper timing, reset
  repeatability, collision termination. Then 30 clear layouts with oracle target and skill; advance at >= 24/30.
  Otherwise isolate pick / transport / release, simplify, or change checkpoint.

## Proposed method
1. **Encode the constraint.** User marks an object protected or movable. Start from sim masks/poses -> 3D exclusion
   volume. Keep the image and target heatmap unchanged (a heatmap has no established meaning for avoidance). Later:
   clicked point + segmentation + depth, report the gap.
2. **Probe a direct approach.** Sample 8 action chunks from the frozen policy at a saved state; decode; FK-check swept
   arm, gripper and carried-object geometry; record the fraction that make progress while respecting clearance.
   Repeat after a fixed amount of guidance. Score: progress toward the active subgoal, minus clearance shortfall along
   the whole path, abrupt motion, departure from the sampled action; reject predicted forbidden contact. Execute a
   short prefix, replan. Sim contacts + final poses as independent outcome checks. Gradient guidance during flow
   sampling if differentiable; else sample ranking (label separately). Compare to a geometry-only motion planner.
3. **Test whether the plan must change.** Alternate grasp faces, vertical lifts, side approaches with a reference
   planner. If no direct route: enumerate permitted blocker moves to free parking poses; check relocation and final
   retrieval feasibility; call existing pick/place skills, verify, retry target. One relocation in the pilot.
   If a path exists but the policy struggles, reset near pre-grasp: reliable completion there -> approach problem;
   repeated contact-stage failure -> targeted demonstration experiment.
4. **Decide when to train.** Calibration split fixes thresholds (feasible proposals, progress stalls, isolated grasp
   success). Escalate steering -> rearrangement when needed; recommend training only if execution failures persist
   under supplied subgoals. Compare with measured training gains on unseen layouts. Deployable rule cannot use future
   outcomes or oracle resets.

## Run plan (proposed counts)
| Stage | Design | Episodes |
|---|---|---|
| A Readiness | 30 clean layouts, frozen policy, supplied target and skill | 30 |
| B Mechanism | 20 layouts x 3 conditions (clear, detour, relocation) x 4 controllers (frozen, best-of-8, guided, guided + one relocation); geometry planner reference | 240 |
| C Training | 20 new layouts x 3 conditions x 5 methods (frozen, best steering, specialist, specialist + replay, specialist + steering); 50 clutter demos -> 200 if the curve warrants | 300 |
| D Permission | 20 paired layouts x 2 permissions x 3 methods, incl. verified blocked cases | 120 |

Fairness: same target/permission info via a common interface; match wall time and action limits; report by number
of policy calls; count data collection and training separately.

**Primary metric:** fraction of feasible episodes ending with a stable target placement, open gripper, and no
forbidden contact throughout. Also task success, violations, max protected-object displacement, time, unnecessary
relocations; correct abstention on verified infeasible scenes scored separately.
**Retention:** old isolated skills and novel layouts before/after training; permission reversal from the same
pre-contact state; deployed system with steering on/off.
**Analysis:** paired layouts, held-out geometry families, bootstrap by layout, multiple training seeds; pilot
discordance sizes the final test. Confirmatory claim: predeclared 5-point noninferiority margin + contact limit.

## Hypothetical outcome (invented numbers, for planning only)
| Controller | Detour | Relocate | Tight grasp | Old tasks |
|---|---|---|---|---|
| Frozen default | 36 | 8 | 18 | 90 |
| Local guidance | 82 | 12 | 26 | 89 |
| Frozen hierarchy | 83 | 74 | 29 | 88 |
| Specialist | 81 | 68 | 76 | 74 |
| Specialist + replay | 80 | 70 | 72 | 87 |
| Specialist + steering | 86 | 82 | 80 | 78 |

Decision-rule test on held-out families: always steer vs always train vs the rule vs hindsight-best; success lost,
demos saved, latency; amortization over 10 / 100 / 1000 deployments.

**First deliverable:** paired videos of one detour, one required relocation and one failed grasp, with contact
traces and the clean baseline.
