# Training a steerable policy: plan after the 2026-12-04 meeting (living draft)

Status: v0, written before the literature surveys in steering/lit/ (A visual + inference-time steering, B fine-tuning
without forgetting, C tasks/data/models) came back; v1 will fold them in. Lab log = NOTES.md, older plan = RESEARCH.md.

## 1. What the meeting asked for (my reading)
- Move away from *language* steering of fine-tuned VLAs (mentors' experience; matches our data).
- Steering through **inference-time hints** and **visual annotations** instead.
- Fine-tune on one task but with **many environments within that task** (dense sampling), so the policy keeps a
  **wide interface**: one policy that can be pointed at different objects / behaviours at test time.
- **Hard tasks without forgetting simple ones.**
- Concrete picture: fine-tune on an apple; at test time a visual annotation marks *which* object among many, and
  (optionally) language says *what* to do with it.

## 2. What our own results already tell us (constraints on the design)
| Evidence | Lesson |
|---|---|
| Outline drawn on Comet's images (never trained with outlines): 3/20 tint, 6/20 outline vs 10/20 | An **untrained** conditioning channel does not steer; it is noise or harm. |
| Hand / no-lift labels, LoRA on the LLM, 13 paired demos: prompt moves actions 5-10x less than sampling noise | A **trained but redundant** channel is ignored: if the target is predictable from the image, the model never needs the condition (shortcut). |
| 12 scripted demos in perturbed scenes: robustness up, p=0.04 vs a control | Dense within-task variation **does** change behaviour, even at tiny scale. |
| CyberWAM: 17/20, occlusion 8/10, but any wording change collapses it | A fixed-prompt model treats language as a key, not a channel. |
| Clutter: 0 clean successes for every model | Precision / avoidance under clutter is unsolved: a natural target for constraint-type steering. |

**Design principle that follows - "ambiguity by construction":** a condition is learned only if, in the training
data, the correct action cannot be predicted without it. So build tasks where the scene *underdetermines* the goal:
several valid targets are present and the annotation is the only thing that says which one. This also gives a
clean measurement of steerability: same scene, move the annotation, does the behaviour follow?

## 3. Candidate research questions
- **RQ1 (core).** Fine-tuning with ambiguity-by-construction annotations: does the policy follow annotations to
  novel targets (new positions, new distractors, unseen target categories, unseen annotation styles) while keeping
  its task skill? Steerability = P(acts on the annotated object) on paired scenes.
- **RQ2 (wide interface / no forgetting).** Does adding the annotated, harder variant destroy the simpler default
  behaviour (single object, no annotation)? Which recipe keeps both (data mixing ratio, frozen VLM vs LoRA vs full,
  co-training)?
- **RQ3 (two channels).** Visual annotation picks the object, language picks the behaviour (e.g. place in left vs right
  bin). When language is *necessary*, does it start to matter? Do the channels stay independent (swap one, the other
  behaviour is unchanged)?
- **RQ4 (inference-time hints).** On top of an annotation-trained policy, can test-time hints that were never trained
  (avoid-region marks, cost guidance on the sampler) steer *how* it acts, e.g. reach without knocking clutter?
- **RQ5 (transfer).** Does the recipe carry to the R1Pro radio task in BEHAVIOR (several radios on the table, one
  annotated)?

## 4. Testbeds
- **T1 - Franka tabletop (my_franka/, fast).** Rs_int, Franka on the breakfast table, 12 graspable objects already
  modelled (apple, orange, banana, lemon, pear, potato, carrot, mug, coffee cup, soda can, toy figure, sponge), a
  Markov scripted pick expert with a configurable target, multi-env collection at ~4 demos/min, a wrist-camera
  diffusion policy at 90%, an exterior camera, pi0.5-DROID weights and Qwen2.5-VL locally. Cheap enough for many
  conditions and >=20-50 rollouts each.
- **T2 - R1Pro radio (BEHAVIOR, slow).** Several radios on the table, one annotated. Data: scripted press (30-60% yield)
  plus the 200 human demos with *synthetic distractors pasted into the images* using the per-frame radio masks we
  already extracted (ambiguity by construction without new sim data).
- **T3 - BEHAVIOR multi-object activities** from survey C, later.

## 5. First experiments (draft)
- **E1 (T1) annotation-conditioned pick.** K = 3-5 objects per scene, random target. Conditions: box outline, mask
  tint, point mark on the exterior image; no-annotation control. ~1500-2000 scripted demos. Policies: diffusion policy
  (3090, hours) first; pi0.5 fine-tune (cluster, or LoRA on the 3090) second. Eval on paired scenes (>=20 scenes x each
  candidate annotated): steer-success, wrong-object rate, plus generalisation splits (unseen positions, unseen
  distractor categories, unseen target category, annotation-style shift).
- **E2 (T1) forgetting.** Continue training E1's policy on a harder variant (clutter / place-in-bin); measure retention
  of E1 and of the plain single-object pick under data-mixing ratios 0 / 10 / 30%.
- **E3 (T1) two channels.** Place the annotated object in bin A or B by language.
- **E4 (T1) inference-time hints** on the E1 policy: avoid-region marks drawn at test time; cost-guided sampling.
- **E5 (T2) transfer** to the R1Pro radio.

## 6. Decisions still open (to settle after the surveys)
- Annotation as pixels drawn on the image (works with any VLA, may tap VLM visual-prompt priors) vs an extra input
  channel (cleaner, needs architecture changes).
- Who produces annotations at test time: the user, ground truth, or a VLM (open-vocabulary detector), and whether
  that makes the problem "too easy" (triviality check from the earlier mentor meeting).
- Model choice beyond diffusion policy + pi0.5 (GR00T? SmolVLA? a world-action model?), and what moves to the cluster.
- Sample sizes: every condition >= 20 paired rollouts (protocol change 2026-12-04).
