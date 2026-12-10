# Training a steerable policy: plan after the 2026-12-04 meeting (living document)

v1 (2026-12-04), after the three surveys: lit/A_visual_and_inference_steering.md (~60 papers),
lit/B_finetune_preserve_steerability.md (~40), lit/C_tasks_data_models.md (tasks, data, models). Lab log = NOTES.md.

## 1. The goal in one sentence
One policy, fine-tuned on a task family with dense within-task variation, that **stays steerable at test time
through a visual annotation** (which object) and inference-time hints (how), without forgetting the plain task -
measured properly (same scene, change only the annotation, does the behaviour follow?).

## 2. What we know (our data + literature)
| Fact | Source | Consequence |
|---|---|---|
| A conditioning channel the training data can solve without is ignored | our language runs (prompt moves actions 5-10x less than noise); LangGap, LIBERO-PRO/CF/Plus (B, A) | **ambiguity by construction**: 2+ valid targets per training scene, annotation is the only disambiguator |
| Untrained marks at test time do not steer | our Comet outline/tint; VP-VLA, Point-VLA had to train with marks (A) | annotations must be in training |
| Counterfactual contrast must come from many *distinct* scenes | LangGap: ~56-150 counterfactual demos/task; CAST 500k pairs/60k scenes (B) | dense scene sampling, not oversampling |
| Visual overlays (boxes, points, traces, masks) have the strongest evidence of staying controllable | Point-VLA (pi0.5: clutter 43->94%), MolmoAct (trace steering 0.75 vs language 0.42), MOO, PEEK (A) | annotation channel = drawn box (Point-VLA found boxes > masks) |
| An auxiliary grounding loss stops the model ignoring the overlay | VP-VLA (lambda 0.1, predict box tokens) (A) | add it if the plain overlay is ignored |
| Erased-target classifier-free guidance strengthens "attend to the target" | TAG on pi0/pi0.5: VLABench 29->55% (A) | inference-time knob; erased views are free in sim |
| "How" instructions (which hand, no-lift) are an open problem | arXiv 2610.21251 (B); our runs | deprioritise; steer *which object* first |
| Frozen VLM + dropped text targets kills language | Knowledge Insulation (B) | for language later: trainable backbone shielded from action grads |
| Forgetting with SFT is mostly fixed by 10-30% replay; LoRA-per-task (CORAL, on a Galaxea R1) also works | B | baseline recipes for "hard task without forgetting" |
| Steerability is almost never measured with a controlled counterfactual test | A (Point-VLA, VP-VLA, PEEK, HAMSTER report clutter success only) | **our measurement protocol is itself a contribution** |
| CyberWAM: best skill (17/20), occlusion-robust, but text is a key | our runs | test a visual target channel for the WAM (This&That / Gen2Act style) later |

## 3. Where our contribution can be (vs Point-VLA / VP-VLA)
1. **Steerability under task-specific fine-tuning**: does an annotation channel survive (or can it be created during)
   fine-tuning on one hard task, and what does it cost in task skill / forgetting?
2. **A controlled steerability benchmark**: counterfactual flip rate on paired scenes, wrong-object rate, success with
   vs without annotation, auto-scored from simulator ground truth, >=20 paired scenes per condition (McNemar).
3. **Long-horizon mobile bimanual setting** (BEHAVIOR R1Pro, moving head camera) instead of tabletop only.
4. **VLA vs world-action model** under the same interface.
Triviality check (earlier meeting): if a VLM can annotate and a policy just reaches the box, the interesting part is
(a) whether the policy *keeps* that interface after hard-task fine-tuning, (b) generalisation to unseen objects and
annotation styles, (c) closing the loop language -> VLM annotation -> policy, which makes one policy "wide".

## 4. Steerability metric (all experiments)
Paired scenes: same scene and seed, only the annotated target changes (each candidate in turn).
- **Steer accuracy** = P(the policy acts on the annotated object). Chance = 1/K.
- **Flip rate** = fraction of scenes where moving the annotation moves the behaviour to the new object.
- **Steered success** = success on the annotated object; **wrong-object rate**; plus success with the annotation
  removed (does the default behaviour survive?).
Controls: no annotation, conflicting annotation, annotation on a held-out category. >= 20 paired scenes per condition.

## 5. Program
### Phase 0 - cheap diagnostics on existing models (local 3090, this week)
- **0a CyberWAM n=20** (running): extend the n=10 cells, then prompt-tolerance cells.
- **0b Visual vs physical clutter failure**: the clutter objects stay physical but are made invisible to the cameras
  (`perturb.py --clutter-invisible`). ft-cont2 and CyberWAM, 20 pairs. If success recovers, clutter failures are
  visual distraction (fixable by annotation / image editing, BYOVLA-style); if not, physical (reach, contact).
- **0c Training-free classifier-free guidance on the prompt** (CAG-style) for the existing pi0.5 checkpoints, measured
  with prompt-sens offline. Expected small (the condition was never learned) - a quick confirmation.

### Phase 1 - annotation-conditioned policy on the fast testbed (T1 Franka, local)
- **1a Data**: steering/franka_steer/collect_choice.py - K = 3-5 of 10 training categories, random target, boxes stored
  so the annotation is drawn at train time. ~1500-2000 demos (~7-9 h). Held out: lemon, toy figure.
- **1b Models**: diffusion policy (LeRobot, exterior + wrist, box drawn on the exterior image) vs the same without the
  box (control, should be at chance) vs box + text-only co-training. Then pi0.5 (LoRA on the 3090; full on the
  cluster), Point-VLA recipe (text-only : text+box co-training), optional VP-VLA grounding loss.
- **1c Eval**: steer accuracy / flip rate on 20+ paired scenes x every candidate; generalisation splits: unseen
  positions, unseen distractor categories, held-out target category, annotation-style shift (box -> point / mask).
- **1d Forgetting**: continue training on a harder variant (clutter, or pick-and-place-in-bin); measure retention of
  the plain pick and of steer accuracy under replay 0 / 10 / 30% (and per-task LoRA).
Decision point: if the diffusion policy cannot reach high steer accuracy, fix the recipe (aux loss, more scenes)
before moving to BEHAVIOR.

### Phase 2 - BEHAVIOR: "turn on the annotated appliance" (R1Pro; cluster for fine-tuning)
- Scenes with 2-3 toggleable devices (radio, table lamp, laptop, loudspeaker...: all have a togglebutton, survey C).
- Data: (i) the 200 human radio demos with synthetic distractors pasted into the images using our radio masks (cheap
  ambiguity); (ii) scripted presses on chosen targets (needs better base motion - ask the BEHAVIOR team about
  MoMaGen code); (iii) 2025 skill segments ("turn on switch") with ground-truth segmentation.
- pi0.5 Point-VLA-style co-training (box drawn on every head frame since the head moves); eval with the Section 4
  metric; then the forgetting test against the plain radio task.
- TAG-style erased-target guidance as an inference-time strength knob.

### Phase 3 - world-action model
- Give CyberWAM a visual target instead of text (needs a light fine-tune: cluster); or select among imagined futures
  with a ground-truth check (FOREWARN-style).

## 6. Models and compute
| Model | Use | Where |
|---|---|---|
| Diffusion policy (LeRobot) | fast T1 iterations | 3090 |
| pi0.5 / openpi | main VLA; LoRA fits the 3090 (~22.5 GB), full FT on the cluster | 3090 + cluster |
| SmolVLA / X-VLA | cheap VLA ablations | 3090 |
| CyberWAM (+ Fast-WAM, Cosmos Policy) | WAM comparison | 3090 inference; cluster training |
| GR00T N1.7 | official 2026 baseline, >= 40 GB | cluster |

## 7. Open questions (to ask mentors)
- Is "which object via annotation" the steering axis they want first, or "what to do with it" (language)?
- Who should produce annotations at test time: ground truth, a person clicking, or a VLM?
- MoMaGen code access for scripted BEHAVIOR data with base motion.
- Cluster: storage quotas and GPU types (decides full vs LoRA pi0.5, GR00T, WAM training).

## 8. Design notes and risks (2026-12-04, after building E1)
**What E1 can and cannot show.** A diffusion policy trained from scratch on box-annotated data will most likely learn
"go to the box" (MOO, Point-VLA). That validates the data, the metric and ambiguity-by-construction, but it is not the
research result. The mentors' question is whether the interface **survives task fine-tuning**, so the central
experiment is two-stage:
- **Stage A (wide interface):** train a policy that follows boxes across many object sets (E1 data, later BEHAVIOR
  multi-appliance data). Measure steer accuracy S_A.
- **Stage B (specialist):** fine-tune it on one hard task (Franka: pick a specific object from clutter, or place in a
  bin with precision; BEHAVIOR: the radio). Measure task success and S_A again.
- **Recipes:** plain fine-tune; replay of Stage A data at 10 / 30%; LoRA-only specialist (base frozen); per-task LoRA
  experts (CORAL); weight interpolation between Stage A and B weights (WiSE-FT); SAM. Plot task success vs retained
  steerability: the trade-off curve is the result (survey B).
For pi0.5 the same two stages apply, with Stage A initialised from the BEHAVIOR checkpoint (R1Pro) or pi05_base.

**Inference-time strength knob.** Train with ~10% of episodes un-annotated (to_lerobot_choice.py --text-frac 0.1).
Then classifier-free guidance on the denoiser, a_guided = a_none + w (a_box - a_none), gives a continuous "follow the
annotation" knob (TAG did this on pi0.5 with erased-target images). Measure steer accuracy and success vs w. Needs a
small change to LeRobot's diffusion sampling (two forward passes per step).

**Risks.**
- Annotation degraded by video compression at 128 px: check a few decoded frames before training; switch to PNG if the
  2-px box is unreadable.
- The scripted pick expert may fail more on elongated objects (banana, carrot, mug): per-category yield is logged;
  balance or drop categories if needed.
- Shortcut: if the target is often the nearest/most central object, the policy can ignore the box. Check the target
  position distribution; the no-annotation control (should be near chance) detects it.
- Exterior camera is fixed relative to the robot in T1 but moves with the head on the R1Pro: Phase 2 draws on every
  head frame (survey A).

**Phase 2 data idea, cheapest first.** Paste a second radio (cut from another frame via its segmentation mask) onto
the table region of each head-camera frame of the 200 human radio demos; draw the box on the real radio. The scene
then underdetermines the target from the first frame, while the actions stay real human actions. Limitation: the
pasted radio is 2D and absent from the wrist cameras, so it mainly forces attention during approach. Real 2-radio
scenes (scripted presses) are the validation set.

## 9. Two-stage experiment, concrete (2026-12-08, queued as unit `stageb`)
- **Stage A** = E1 v2 `choice_box` (box on a random one of 3-5 objects, 40k steps).
- **Stage B** = the mentors' apple example: every episode picks the apple, among 5-7 objects placed closer together
  (MIN_SEP 0.09 vs 0.11); box drawn on the apple. ~1000 episodes (collect_stageb.py, seeds 100-104).
- **Recipes**: fine-tune A on B for 10k steps with Stage A replay of 0 / 10 / 30 % of episodes; WiSE-FT blends of A
  and the no-replay specialist at alpha 0.25 / 0.5 / 0.75 (no retraining). All Stage B datasets reuse Stage A's
  normalisation stats (LeRobot otherwise re-normalises to the new dataset on fine-tune, which by itself shifts inputs).
- **Metrics per model**: taskB = apple success in dense scenes (30 scenes); steerA = Stage A steer accuracy
  (20 scenes x every object); confl = dense apple scenes with the box on each object - for non-apple targets this is
  the box against the specialist prior ("does it still go where we point, or to the apple?").
- **Expected**: plain fine-tune raises taskB and drops confl (goes to the apple), replay and WiSE-FT trade between
  them; the result is a curve of taskB vs confl/steerA. Interesting outcomes: (a) steerA survives but confl collapses
  (the interface survives only where the specialist has no prior), (b) WiSE-FT dominates replay (free, post hoc).
- **Strength knob** (unit `cfg-sweep`): guidance w in {0, 0.5, 1, 1.5, 2, 3} on `choice_boxtf`. A natural follow-up
  is guidance on the Stage B specialist to push it off the apple prior at test time (needs a B model trained with
  some unboxed episodes).
- **Not yet built**: VP-VLA-style auxiliary loss (predict the box centre from the image features). For the diffusion
  policy this needs a subclass with an extra head on the ResNet features; build only if v2 shows a high no-pick rate
  with the box ignored.

## 10. E1 v3 idea: raise the expert ceiling (2026-12-10, design only)

v2 finding: the box policy (0.59) sits at the expert ceiling (~0.57). Failures are no-picks on objects the scripted
expert itself rarely lifts (orange 0 demos, mug 21, sponge 54 of ~200 attempts each). The steerability question is
answered for this testbed (45/46 lifts are the boxed object); the next gains are in the expert, which also matters for
Stage B (a harder "specialist" task needs an expert that can do it).
- Add wrist yaw to the action (5-D: dpos, dyaw, grip). Expert aligns the gripper with the object's short horizontal
  axis (from its oriented bbox) before descending. Expected to fix the sponge/can/mug drop caused by random yaw.
- Orange: check its bbox width against the Franka's 8 cm opening; if too wide, scale it to ~0.9x (an asset scale
  in collect_choice, not a core change) or use an offset two-finger grasp.
- Expect expert success at ~85%+ for all categories -> steer ceiling ~0.85, which makes box vs none vs Stage B gaps
  much easier to resolve at n=76 trials.
- Cost: re-collect (~14 h) and retrain all E1 models; only worth it after the v2 none/boxtf and Stage B results are in.
Throughput note: lerobot-train on the 128 px AV1 dataset is data-loader bound (pyav decode, ~40 steps/min, GPU mostly
idle) -> a 40k-step run takes ~14 h. For v3, store frames as uint8 image arrays (or decode once to a memmap) instead.
