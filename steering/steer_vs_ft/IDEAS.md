# IDEAS — original directions, with reasons to pursue or drop

Living file. Newest thinking at the top of each section. Status tags: [active] [queued] [parked] [rejected].

## 0. First-principles framing (2026-12-11, before any ToyBlocks result)

A frozen policy pi(a | o, c) defines a distribution over behaviours at every state. A new deployment constraint C
(an obstacle to avoid, a region to stay out of, a blocked grasp) defines a feasible set F of behaviours. What an
intervention can do depends on **where F sits relative to what the policy can already produce**:

| Regime | Where F is | What works | Cost scales with |
|---|---|---|---|
| R1 selection | F has non-negligible mass p under pi at the decision states | rejection / best-of-N with a checker | 1/p samples per decision (and a reliable checker) |
| R2 deformation | F is just outside the support, reachable by small action edits that the policy's closed loop tolerates | gradient guidance during sampling, local trajectory optimization | guidance strength vs. the policy's tolerance to off-manifold actions |
| R3 re-sequencing | no single-skill behaviour is in F, but a sequence of existing skills (or a different subgoal) reaches it | hierarchical: change the plan / subgoal / target point, keep the low-level policy | planner + feasibility checks |
| R4 acquisition | nothing in the skill repertoire reaches F | demonstrations + weight update | demo collection + training (+ retention risk) |

The question "when is steering enough?" becomes: **which regime is a constraint in, and can we tell cheaply before
spending the demo budget?** Three ingredients must all hold for steering (proposal's point, sharpened):
(i) an objective that is checkable (cost / constraint), (ii) a proposal distribution that puts mass on F (support),
(iii) a search budget that finds it in time. Each has a cheap probe:
- (ii) **support probe**: draw N chunks at saved states, count the fraction p that satisfy C and make progress.
- (iii) **budget model**: with per-decision success p_t, best-of-N episode success ~ prod_t [1 - (1 - p_t)^N]
  x execution success. Predicts a full success-vs-N curve from a few probes. Testable!
- (i) **checker fidelity**: compare predicted violation (FK swept volume) vs simulator contacts.

## 1. Ideas

### 1.1 [active] Steering scaling curve and an "exchange rate" between inference compute and demonstrations
Measure success vs N (best-of-N, 1..64) and success vs number of fine-tuning demos (0, 10, 50, 200) on the same
paired layouts. Report the N that matches k demos: a demonstrations-equivalent of inference compute, per constraint
family. Prediction: in R1 the curves cross at small N; in R4 no N helps. Novel framing (check literature agent's
report): we know of best-of-N scaling for VLAs (RoboMonkey) but not a matched comparison against demo count.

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
an oracle plan, in scenes with 4-10 blocks that are in the training distribution. If best-of-N / guidance with a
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
- Reproducing VLS-style avoidance alone: the proposal already notes it adds little.
- Language as the constraint channel: our radio work showed fine-tuned VLAs are prompt-blind (NOTES 2026-12-01/02)
  and CyberWAM treats text as a key. Constraints go through an explicit geometric interface instead.
