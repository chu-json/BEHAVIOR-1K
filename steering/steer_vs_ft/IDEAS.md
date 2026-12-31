# IDEAS — original directions, with reasons to pursue or drop

Living file. Newest thinking at the top of each section. Status tags: [active] [queued] [parked] [rejected].

## 0. First-principles framing (2026-12-11, before any ToyBlocks result)

A frozen policy pi(a | o, c) defines a distribution over behaviours at every state. A new deployment constraint C
(an obstacle to avoid, a region to stay out of, a blocked grasp) defines a feasible set F of behaviours. What an
intervention can do depends on **where F sits relative to what the policy can already produce**:

| Regime | Where F is | What works | Cost scales with |
|---|---|---|---|
| R1 in-support | F has non-negligible mass p under pi at the decision states | light guidance / noise-space steering nudges sampling toward F | small guidance strength |
| R2 deformation | F is just outside the support, reachable by small action edits that the policy's closed loop tolerates | gradient guidance during sampling, local trajectory optimization | guidance strength vs. the policy's tolerance to off-manifold actions |
| R3 re-sequencing | no single-skill behaviour is in F, but a sequence of existing skills (or a different subgoal) reaches it | hierarchical: change the plan / subgoal / target point, keep the low-level policy | planner + feasibility checks |
| R4 acquisition | nothing in the skill repertoire reaches F | demonstrations + weight update | demo collection + training (+ retention risk) |

The question "when is steering enough?" becomes: **which regime is a constraint in, and can we tell cheaply before
spending the demo budget?** Three ingredients must all hold for steering (proposal's point, sharpened):
(i) an objective that is checkable (cost / constraint), (ii) a proposal distribution that puts mass on F (support),
(iii) a search budget that finds it in time. Each has a cheap probe:
- (ii) **support probe**: draw N chunks at saved states, count the fraction p that satisfy C and make progress.
- (iii) **guidance-reach model**: how far (in action space) guidance must push samples to enter F, vs how far the
  policy's closed loop tolerates being pushed off its manifold before execution quality degrades.
- (i) **checker fidelity**: compare predicted violation (FK swept volume) vs simulator contacts.

## 0.5 Probes that could predict the cheapest sufficient intervention (2026-12-11, no best-of-N)
At saved pre-contact states of a layout family, each probe is cheap and policy-specific:
- **P1 guidance cost-to-feasibility**: the smallest guidance strength that makes the predicted chunk satisfy the
  constraint, and whether the guided chunk still makes progress toward the subgoal (predicted EE reaches the target).
  Small strength + progress kept -> trajectory-level steering suffices (R1/R2).
- **P2 deadlock signature**: in closed loop, local guidance + a policy that keeps "pulling" through the obstacle
  -> stall (EE speed ~0 near the obstacle, repeated re-approach). Predicts that the fix must move up a level (subgoal /
  via-point / plan), not more guidance.
- **P3 geometric feasibility** (cuRobo, same scene info): direct route exists? If not, does one relocation of a
  permitted object make it feasible? -> trajectory vs re-sequencing vs abstain.
- **P4 isolated execution**: reset just before the contact phase in the constrained scene; can the frozen policy
  complete the grasp/place? If not even then -> execution capability is missing -> training (R4).
The deployable rule may only use P1-P4 at the start of an episode (no outcomes, no oracle resets mid-episode).

## 0.6 "Steering debt" (original hypothesis, 2026-12-11)
Steering buys constraint satisfaction now by pushing the robot into states the policy rarely saw (e.g. carrying a
block high over a tower). The frozen policy then has to continue from there; if those states are off its training
distribution, later skills degrade. Fine-tuning does not pay this debt (the specialist sees such states in its
demos). Measurable: (a) downstream sub-goal success after a steered segment vs after an unsteered one, on paired
layouts; (b) the policy's own action-sample spread at steered vs typical states as an off-distribution signal.
Prediction: the steering-vs-specialist gap grows with the required deviation, and sample spread at the steered
states predicts it. This would explain "when steering is not enough" by a mechanism rather than by a threshold.

## 1. Ideas

### 1.1 [revised 12-11] "Exchange rate" between guidance strength / inference compute and demonstrations
Measure success vs guidance strength / steering compute and success vs number of fine-tuning demos (0, 10, 50, 200)
on the same paired layouts; report which demo budget a steering level matches, per constraint family.
NOTE (user, 2026-12-11): best-of-N / sample-and-select is NOT steering for this project and is outdated; do not use
it as a method or baseline. Drawing a few frozen samples is allowed only as a diagnostic of the policy's support.

### 1.2 [active] Support probe as the predictor of the cheapest intervention
At a few saved pre-contact states per layout family: p_sat (frozen samples), p_sat after guidance, planner
feasibility of a direct route, planner feasibility after one relocation, isolated-skill success from a pre-grasp
reset. Fit thresholds on a calibration split, predict the regime for held-out families, compare to measured outcomes
of every intervention. This is the proposal's candidate contribution, made concrete as a quantitative model (1.1's
formula) rather than a set of heuristics.

### 1.3 [active] The target heatmap as a mid-level steering channel
ManiFlow-TB is conditioned on a target point (heatmap) from the high-level policy. Moving that point is a
zero-training steering knob between "change the trajectory" and "change the plan": e.g. place the release point
off-centre, or point at a via-point first. Test what the channel can and cannot express (grasp location? approach
side?). Cheap, uses an existing input, and is the kind of interface a VLM/agent can drive.

### 1.4 [queued] In-distribution collisions of the released model
The model card reports ~25% of held-out episodes end in a collision (a non-target block moved > 2 cm) even with
an oracle plan, in scenes with 4-10 blocks that are in the training distribution. If cost guidance with a
clearance cost removes most of these, that is a direct "steer instead of train more" result on the authors' own
benchmark, before any new shift. Measures checker fidelity and support at the same time.

### 1.5 [queued] Gripper-yaw alternatives for tight grasps (R1 vs R4 boundary)
Blocks are cubes, so grasps along either horizontal axis are in the demos. A neighbour flush against two faces
blocks one axis: the other is still in the support (R1). Neighbours on all four sides block both: requires
relocation (R3) or a non-top grasp (R4). A clean, geometric dial across regimes in one scene family.

### 1.6 [queued] Steer-then-distil (self-improvement without demonstrations)
Run the steered controller, keep its successful clean rollouts, fine-tune on them. Compare with expert-demo
fine-tuning on retention and on responsiveness to a reversed constraint. Precedent to check: Self-Demonstrated
Generative Control. Question: does distilling the steering into weights reintroduce the lock-in that steering
avoided?

### 1.7 [parked] Permission reversal from a mid-reach state
Proposal's ReSteer-inspired test: save the state mid-reach, flip "movable" <-> "protected", resume. A frozen policy
+ steering responds instantly by construction; a specialist trained to relocate may keep relocating. Do after the
core regimes are measured.

## 2. Rejected / deprioritised (with reasons)
- Best-of-N / sample-and-select as a steering method (user, 2026-12-11: outdated, not what we call steering).
- Reproducing VLS-style avoidance alone: the proposal already notes it adds little.
- Language as the constraint channel: our radio work showed fine-tuned VLAs are prompt-blind (NOTES 2026-12-01/02)
  and CyberWAM treats text as a key. Constraints go through an explicit geometric interface instead.

## 3. Day-2 ideas (2026-12-12, after the corrected analysis)

### 3.1 Where does failure variance live? (NEW, candidate core contribution)
Finding (clean Easy Val 0-29, 6 frozen repeats): only 24% (knock) / 30% (failure) of outcome variance is
between-scene; no episode always fails; leave-one-run-out AUC ceiling for ANY scene-based predictor = 0.62-0.65.
The checker's first-chunk prediction is at chance (AUC 0.38-0.50); risk becomes visible ~2-9 s before a knock
(0.5 cm threshold: 90% of knocks flagged, median lead ~4 s, 36% false alarms on clean episodes).
Hypothesis H-var: the right adaptation mechanism tracks the *source* of failure variance.
 - within-scene (aleatoric, execution noise) -> online, risk-triggered correction (adaptive steering, retry/recovery);
   a-priori decisions (fine-tune for this scene type) cannot target it.
 - between-scene (structural, layout-determined) -> a-priori intervention selection is possible: steer if the
   good behaviour is in the policy's support, re-sequence if locally infeasible, train if outside support.
Prediction: along a difficulty sweep (neighbour gap 20 -> 2 mm, tower height, passage width) the between-scene share
rises, and so does the value of scene-level intervention selection. Measure: variance decomposition + leave-one-out
ceiling per difficulty level (needs >= 3 repeats per condition: none + probe already give 2).
Why it generalises: it is a statement about policies + environments, not blocks; the same decomposition applies
to any stochastic policy (pi0.5, diffusion policies) and any deployment shift.
Update 15:08 (perturbed families): adjacent 5 mm share ~0 (harder, yet pure noise), tower:2 ~0.4. The prediction
"share rises with difficulty" is falsified as stated; the share tracks the failure MECHANISM, not difficulty.
Risk-gated guidance helped both (+17 pts). Revised claim: share = ceiling for scene-level (a-priori) selection;
online gating reaches the within-scene part; the between-scene part needs escalation (always-on guidance,
different grasp, re-sequencing, fine-tuning). Test: gate-then-escalate controller (escalate after a risky
gated call fails to clear, or after a failed grasp attempt) on the day-5 levels.

### 3.2 Guidance trades knocks for stalls
Clean scenes, pooled over 3 frozen repeats: guidance turned 8 knocks into successes but 13 successes into
timeouts (mostly pick stalls). Hypothesis: the cost forbids contact geometry the task requires (fingertips within
mm of the block under a stacked pick target). Test: stage-aware protection (release the pick target's support):
queued as *_guidesa (day 4). General lesson: a constraint objective must be conditioned on the skill phase;
otherwise steering fights the task. Measure per stage via steer.jsonl + sub-goal logs.

### 3.3 Support vs elicitation (probe / bon / guide)
probe logs, per call, the fraction of K=8 frozen samples that are predicted clear, the best sample's clearance, and
the sample spread. Three regimes: (a) the frozen draw is clear already (no intervention), (b) some samples are clear
(selection suffices -> best-of-N baseline should match guidance), (c) none clear but guidance finds a clear chunk
(elicitation beyond the sampled support) or fails (needs re-planning / training). The fraction of (b) vs (c) per
scene family is a direct test of "steering only reweights the support".

## 4. After the FT evaluation (2026-12-31, proposed)

### 4.1 Interpolate the weights: how much of the specialist do we need? (next, no training)
theta = (1-a) * frozen + a * FT-Adj 16k, a in {0.25, 0.5, 0.75}, on all families. RETAIN (see RESEARCH_PROPOSAL prior work) reports that
interpolation keeps old skills. Question for us: is there an a that keeps moved-target success while gaining on neighbour scenes, and does
interpolation + steering beat either alone? Cheap (about 1.7 GPU-hours per a and run) and it is the fair "best fine-tune" baseline
before claiming that specialisation costs generalisation. Choose a on dev scenes, confirm once on splits/final_holdout.json.

### 4.2 Steer-then-distil: fine-tune on the policy's own steered successes (extends 1.6)
Hypothesis: fine-tuning costs competence partly because expert demos are off the policy's own distribution (21-24% of expert action rows
leave the released action band vs 1% for Val, audit section 4). Successful STEERED rollouts stay near it. Train FT-Self on them (Val 200-999
sources, same drop list, same number of demos / steps as FT-Adj) and compare with FT-Adj: own-family gain, moved-target loss, clean loss.
Prediction: smaller generalisation loss at equal own-family gain. If the loss is the same, narrow scene coverage is the cause, not the
action source. Either answer is informative; needs no expert demos, which is the practical appeal. Check first: rollout recording
(--save-lerobot) with the perturbed queue, and that recorded labels are the executed (steered) actions.

### 4.3 Unseen combination: neighbour clutter + moved target
No fine-tuned arm saw both together. Tests whether steering composes (constraint added at run time) where specialists need new data.
