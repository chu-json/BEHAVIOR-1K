# C. Tasks, data generation and models for "object-choice with visual annotation" (survey, 2026-12-04)

Scope: the mentors' idea. Fine-tune on a task family, for example "do X with the apple". At test time the policy
must choose which object to act on from language plus a visual annotation (a mask, outline, box or point) on one
object among many. That needs dense sampling within one task, "hard tasks without forgetting simple ones", and "one
policy with a wide interface". This file covers (1) suitable tasks and assets in this repo, (2) the data-generation
and referring-manipulation literature, (3) models, and (4) shortlists and risks. Claims I could not check against a
primary source are marked **UNVERIFIED**. Facts about the repo were checked on disk today. Where a fact comes from
memory, the paper link is given.

Related files: `steering/LITERATURE.md` (2026-11-20 steering survey, CyberWAM), `steering/RESEARCH.md`,
`steering/NOTES.md`.

---

## Part 1: BEHAVIOR tasks and assets in this repo

### 1.0 What data exists (checked)

| Source | Content | Notes |
|---|---|---|
| 2026 challenge demos (`datasets/2026-challenge-task-instances/metadata/task.jsonl`, `docs/challenge/dataset.md`) | **100 tasks x 200 teleop demos = 20,000** (HF `behavior-1k/2026-challenge-demos`, 3.27 TB; raw HDF5 1.44 TB) | RGB + depth only, **no segmentation** in the LeRobot release. Raw HDF5 + `OmniGibson/scripts/learning/replay_obs.py` can re-render any modality (seg_instance_id included). |
| 2026 skill annotations (`annotations/` folder of the HF dataset) | **270,600 skill segments, 31 skill types, about 27 per trajectory**. Types include "pick up from", "place in", "place on", "place in next to", "turn on switch", "press", "open drawer", ... | This is the cheapest source of "do skill S with object O" segments across 100 tasks. **UNVERIFIED** whether each segment names the object instance (needed to render the referent mask). Check one annotation file before planning around it. |
| 2025 challenge demos (local: `/home/behavior/ext/data/2025-challenge-demos`, only task 0 downloaded, 200 eps) | **50 tasks x 200 = 10,000** demos. Tasks = indices 0-49 of the 2026 list (radio ... make_pizza) | **Includes `seg_instance_id`** for all 3 cameras (already decoded for the radio in `radio_ft/ep_*_seg.npz`). |
| Our scripted radio demos (`/home/behavior/ext/data/scripted_demos`) | PressAssist v4/v5 scripted press + demo recorder | Success: clean scene 3/4 to 10/30, clutter6 5/30, occluder 0/30, yaw90 0-2/13 (NOTES.md, 2026-11-28). **Base navigation is the bottleneck, not the press.** |
| `my_franka/` (Rs_int, Franka + apple) | Scripted Markov expert 92%, multi-env collection (4 scenes = 41 env-steps/s), DP 90% | Off-embodiment, but the fastest place to get dense apple object-choice data. |

Mean demo length is `length` frames / 30 fps, from `task.jsonl`.

### 1.1 Candidate tasks (from 2026 challenge list + BDDL)

"Fit" means how naturally the task becomes "same scene, N candidate objects, annotate one, do X with it".

| Task (idx) | Objects / surfaces (BDDL) | Scene | Demos (2025 / 2026) | Mean demo length | Fit for object-choice | Scripted gen feasibility |
|---|---|---|---|---|---|---|
| **turning_on_radio** (0) | radio_receiver on table, living room; goal `toggled_on` | house_double_floor_lower | 200 (with seg) / 200 | 72 s, 5.7 m travel | **High.** Add 2-4 other togglable appliances on the same table ("turn on the highlighted device"). All candidate assets have a `togglebutton` link (checked below). | **Yes, already partly built** (PressAssist IK press + recorder). It generalizes to any togglebutton link. Weak point: base approach in clutter. Fix with a fixed pre-grasp base pose / short approach. |
| **picking_up_trash** (1) | 3 cans of soda (living room) -> ashcan (kitchen) | house_double_floor_lower | 200 (seg) / 200 | 176 s, 16 m | **High** for choice ("the annotated can"), 16 can models. The cross-room navigation adds horizon without adding choice. | Medium. Pick of a can is easy, but long navigation. Truncate to "pick the annotated can and place it in a nearby bin". |
| **composting_waste** (90) | half_banana + half_pomegranate on countertop -> ashcan | Rs_int | 0 / 200 | 121 s, 6.4 m | **High.** Already 2 graspable items, short. Add an apple, lemon, etc. as distractors. | **Good.** Short pick-and-place in Rs_int, the same scene as `my_franka`. |
| **organizing_art_supplies** (59) | glue_stick, rubber_eraser, paintbrush, marker on desk -> carryall | house_double_floor_upper | 0 / 200 | 206 s, 11.5 m | **High.** 4 small items on one desk. "Put the highlighted one in the carryall" is a natural sub-goal. | Medium. Thin/small objects (marker, eraser) make grasps hard. |
| **store_honey** (83) | jar_of_honey countertop -> inside cabinet | Rs_int | 0 / 200 | 226 s, 12 m | Medium. Add jars and bottles as distractors. The cabinet open is a hard prefix. | Medium. Articulated cabinet. |
| **installing_a_scanner** (92) / **installing_a_modem** (77) / **installing_a_fax_machine** (89) | toggle + `nextto`/`ontop` | office / Rs_int | 0 / 200 each | 142 / 80 / 136 s | Medium. Toggle-family siblings of the radio. Good "simpler tasks to not forget" in a toggle-skill policy. | Medium (needs placement plus toggle). |
| **installing_smoke_detectors** (63), **hanging_pictures** (34), **attach_a_camera_to_a_tripod** (35) | `attached` (fire_alarm to wall_nail, poster to nail, camera to tripod) | various | 200/200 for 34, 35; 0/200 for 63 | 86 / 80 / 130 s | Low-medium. Single-object attach. Choice would be "which nail". | Hard (attachment alignment). |
| **make_rose_centerpieces** (56) | 3 roses -> vase -> coffee table | house_double_floor_lower | 0 / 200 | 151 s | Medium. Thin stems and the `inside` check is fragile (README tips). | Hard. |
| **sorting_bottles_cans_and_paper** (52), **sorting_books_on_shelf** (99), **outfit_a_basic_toolbox** (19), **preparing_lunch_box** (12), **assembling_gift_baskets** (26), **setting_the_table** (64) | multi-object sort/pack | various | 200/200 for 12, 19, 26; 0/200 for others | 258-869 s | **High as the "hard task"** in hard-vs-simple experiments. Each contains many "pick object k, place in container j" skill segments, a natural source of object-choice sub-episodes. | Not end-to-end. Use human demo segments plus skill annotations instead. |
| Non-challenge BDDL with apples: `clearing_table_after_snacks` (half apples -> compost bin), `paying_for_purchases`, `clean_apples`, `bag_groceries`, `putting_meal_on_plate` | small | not in challenge scenes / instances | **0 demos** | n/a | Good semantics ("the apple") but no instances and no demos. Needs scene sampling (BDDL sampling works in OmniGibson, but adds time). | Scripted only. |

1018 BDDL activity definitions exist in `bddl3/bddl/activity_definitions/`. Only the 100 challenge tasks have demos and
pre-sampled instances (`datasets/2026-challenge-task-instances/scenes/*`).

### 1.2 Assets for distractors (checked in `datasets/behavior-1k-assets`, v3.9.0)

- 2710 categories, 1829 object category folders.
- Small tabletop graspables (model counts): apple 13, lemon 13, pear 4, banana 4, orange 3, peach 1, mug 14,
  bowl 47, plate 50, can_of_soda 16, bottle_of_beer 31, water_bottle 2, carton 7, hardback 255, notebook 36,
  pencil 70, marker 24, pen 9, teddy_bear 5, tennis_ball 1, softball 1, stapler 2. `steering/perturb.py` already uses
  mug, bowl and apple models for clutter.
- **Togglable tabletop appliances** (models; how many have a `togglebutton` meta link in `misc/metadata.json`):
  radio 2/2, table_lamp 34/34, laptop 6/6, loudspeaker 5/5, desk_phone 3/3, blender 3/3, coffee_maker 2/2,
  electric_fan 2/2, microwave 7/7, toaster 1/1, electric_kettle 1/1, calculator 1/1. alarm_clock has 0/3, so it is
  not togglable. 196 synsets carry the `toggleable` property
  (`bddl3/bddl/generated_data/properties_to_synsets.json`).
  => A "turn on the annotated appliance" family is fully supported by existing assets and the existing
  ToggledOn state.
- OmniGibson `action_primitives/` has GRASP / PLACE_ON_TOP / PLACE_INSIDE / TOGGLE_ON primitives. The starter
  (non-symbolic) set needs curobo (`[primitives]` extra), which is **not installed** in the `behavior` env. The
  symbolic set teleports, so it is useless for demos.
- Ground-truth segmentation in our live sim: `seg_semantic` segfaulted at sensor init on this Isaac build
  (NOTES.md l.522). Masks for annotation must come from `seg_instance_id`, or by projecting object poses/AABBs.
  **Check `seg_instance_id` live before relying on it.**

---

## Part 2: Literature on dense within-task variation and object-choice manipulation

### 2.1 Demo generation from few demos (MimicGen family)

| Work | Idea | How variation is made | Scale | Code | Relevance |
|---|---|---|---|---|---|
| **MimicGen** (Mandlekar et al., CoRL'23) [arXiv 2310.17596](https://arxiv.org/abs/2310.17596) | Split demos into object-centric subtask segments. Transform each segment into the new object's frame and replay. | New object poses / instances, new scenes | ~200 human -> 50k demos, 18 tasks | [NVlabs/mimicgen](https://github.com/NVlabs/mimicgen) | **Core recipe for us.** Retarget a "press/pick object A" segment onto object B in the same scene to get same-scene, different-target pairs. Needs per-frame object poses (raw HDF5 replay has them). |
| **SkillMimicGen** (Garrett et al., CoRL'24) [2410.18907](https://arxiv.org/abs/2410.18907) | Replays only the contact-rich skill segments and motion-plans the transit between them | Poses, clutter | 60 -> 24k demos | (MimicGen ecosystem; code **UNVERIFIED**) | Planned transit fixes our "base never reaches the object" failure mode. |
| **DexMimicGen** (Jiang et al., ICRA'25) [2410.24185](https://arxiv.org/abs/2410.24185) | Bimanual / humanoid extension with coordination/sequencing constraints | Poses | 60 -> 21k | [dexmimicgen.github.io](https://dexmimicgen.github.io/) | Bimanual R1Pro analogue. |
| **MoMaGen** (Li et al., ICLR'26, Stanford) [2510.18316](https://arxiv.org/abs/2510.18316) | MimicGen for **multi-step bimanual mobile manipulation in OmniGibson** (Galaxea R1). Solves base placement and camera visibility as hard/soft constraints, with cuRobo planning. | Object poses, base and head-camera poses | 1 source demo -> 1000s; real R1 60% after 40 real demos | [momagen.github.io](https://momagen.github.io/) (code release **UNVERIFIED**) | **Most directly reusable**: same simulator, same robot family. It solves exactly the base-placement failure our scripted radio generator hit. Ask the BEHAVIOR team for code. |
| **IntervenGen** (Hoque et al., IROS'24) [2405.01472](https://arxiv.org/abs/2405.01472) | Generates corrective interventions from a few human corrections | Perturbed states plus recovery | 10 -> ~1k interventions | NVIDIA (**UNVERIFIED** public code) | Recovery data for "policy commits to the wrong object and then switches". |
| **DemoGen** (Xue et al., RSS'25) [2502.16932](https://arxiv.org/abs/2502.16932) | Edits 3D point clouds and action trajectories of one demo, with no sim rollouts | Object spatial configs | 1 demo -> many | [demo-generation.github.io](https://demo-generation.github.io/) | Cheap augmentation, but point-cloud based. Less useful for an RGB VLA. |
| **CP-Gen** (Lin et al., CoRL'25) [2508.03944](https://arxiv.org/abs/2508.03944) | Skills become keypoint-trajectory constraints. Optimizes joints so the keypoints track the transformed path. | Pose **and geometry** (new object shapes) | 1 demo. 77% avg policy success vs 50% for the best baseline | [cp-gen.github.io](https://cp-gen.github.io/) | Lets one retarget across **object categories** (radio button -> lamp switch), which our target swap needs. Requires manual keypoints. |
| DreamGen (NVIDIA, 2025) [2505.12705](https://arxiv.org/abs/2505.12705) | Video world model generates "neural trajectories" plus an inverse-dynamics model for actions | New verbs/envs from video | **UNVERIFIED** numbers | GR00T-Dreams | Alternative synthetic source using a WAM. Speculative for us. |

### 2.2 Benchmarks built around object choice / dense variation

| Work | How variation is made | Scale | Link | Relevance |
|---|---|---|---|---|
| **LIBERO** (Liu et al., NeurIPS'23 D&B) [2306.03310](https://arxiv.org/abs/2306.03310) | LIBERO-Object = same layout, "pick *the X* and put it in the basket" with distractors. LIBERO-Goal = **same scene, different goals**. Also Spatial and Long. | 130 tasks, 50 demos each | [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | Template for our experiment: Object suite = choice, Goal suite = steerability. Follow-ups LIBERO-PRO / LIBERO-Plus (2025) show many VLAs ignore the instruction and succeed by memorized layout (**UNVERIFIED** exact numbers; see LITERATURE.md B4). That is exactly the failure we must control for. |
| **VIMA-Bench** (Jiang et al., ICML'23) [2210.03094](https://arxiv.org/abs/2210.03094) | **Multimodal prompts**: text interleaved with object/scene images ("put {img} into {img}"). 17 templates, 4-level generalization protocol. | 650k scripted trajectories | [vimalabs.github.io](https://vimalabs.github.io/) | Closest precedent for "visual annotation as part of the prompt". Its generalization levels (placement, combinatorial, novel task, novel object) are a ready evaluation protocol. |
| **RLBench** (James et al., RA-L'20) [1909.12271](https://arxiv.org/abs/1909.12271) | 100 tasks, each with **variations** (which colored block/cup, which button, how many). Scripted waypoint demos, unlimited. | Unlimited | [stepjam/RLBench](https://github.com/stepjam/RLBench) | Precedent for scripted dense within-task variation. PerAct / RVT were trained on it. COLOSSEUM [2402.08191](https://arxiv.org/abs/2402.08191) adds 14 perturbation axes. |
| **CALVIN** (Mees et al., RA-L'22) [2112.03227](https://arxiv.org/abs/2112.03227) | Language-annotated play data. 34 tasks, chains of 5 instructions, env splits A-D | 24h play | [mees/calvin](https://github.com/mees/calvin) | Long-horizon language chaining. Same-scene, many-instruction evaluation. |
| **RoboCasa** (Nasiriany et al., RSS'24) [2406.02523](https://arxiv.org/abs/2406.02523) | 120 kitchens, 2500+ objects, 100 tasks. Human demos + MimicGen expansion. | 100k+ generated | [robocasa.ai](https://robocasa.ai/) | Shows how far object/scene randomization plus MimicGen goes. Pick-and-place atomic tasks are close to ours. |
| Referring-expression grasping: OCID-Ref, RoboRefIt/VL-Grasp [2308.00640](https://arxiv.org/abs/2308.00640), REGRAD, INVIGORATE [2108.11092](https://arxiv.org/abs/2108.11092), RoboRefer [2506.04308](https://arxiv.org/abs/2506.04308) | Cluttered scenes with an expression that picks one instance (attributes, spatial relations), sometimes interactive disambiguation | 10k-100k images | see papers | Grounding datasets/metrics (referent accuracy). Mostly perception-only, not closed-loop policies. |
| **GenSim / GenSim2** (Wang et al., ICLR'24 / CoRL'24) [2310.01361](https://arxiv.org/abs/2310.01361), [2410.03645](https://arxiv.org/abs/2410.03645) | LLM writes task code (GenSim, in CLIPort sim). Multimodal LLM + keypoint (kPAM) solver for articulated tasks (GenSim2). | 100+ tasks; GenSim2 ~100 articulated tasks | [gen-sim.github.io](https://gen-sim.github.io/), [gensim2.github.io](https://gensim2.github.io/) | Automating "many sibling tasks". In BEHAVIOR, the BDDL plus an LLM could propose variants ("turn on the lamp"). |
| **RoboGen** (Wang et al., ICML'24) [2311.01455](https://arxiv.org/abs/2311.01455) | Generative simulation: propose task, build scene, decompose, solve with RL / motion planning | Unbounded | [robogen-ai.github.io](https://robogen-ai.github.io/) | Heavier than we need. |
| Factor / scaling studies: "Decomposing the Generalization Gap" (Xie et al., 2024) [2307.03659](https://arxiv.org/abs/2307.03659); "Data Scaling Laws in Imitation Learning" (Lin et al., 2024) [2410.18647](https://arxiv.org/abs/2410.18647); domain randomization (Tobin'17) | Which variation axes matter. Environment and object diversity beat more demos per environment. | n/a | papers | Supports "many objects x few demos each" over "many demos of one radio". |

### 2.3 Object-centric / instance-conditioned / visually prompted policies

| Work | Conditioning signal | Link | Relevance |
|---|---|---|---|
| **Point-VLA "Point What You Mean"** (Dec 2025) [2512.18933](https://arxiv.org/abs/2512.18933) | Boxes drawn on camera images as referents, on a pi0-based policy. Ablation: **box overlay beats object-only masking and text box coordinates**. Masking removes useful context. | arXiv | **Most on-point prior work**: pi0 family plus drawn-box referents. Our experiment must be positioned against it. Novelty must come from mobile bimanual, long-horizon, steering-after-fine-tune and forgetting. |
| **VP-VLA** (2026) [2603.22003](https://arxiv.org/abs/2603.22003) | Planner emits a crosshair at the target-mask centroid plus a placement box. Auxiliary grounding loss. | arXiv | Same interface idea plus a grounding loss we could copy. |
| **ControlVLA** (2025) [2506.16211](https://arxiv.org/abs/2506.16211) | ControlNet-style zero-init branch adds object-centric (mask) features to a pretrained VLA | arXiv | Adds a mask channel **without disturbing pretrained weights**, which addresses forgetting. |
| Visual Attentive Prompting "Bring My Cup!" [2512.20014](https://arxiv.org/abs/2512.20014); VLA^2 [2510.14902](https://arxiv.org/abs/2510.14902); OBEYED-VLA [2512.22519](https://arxiv.org/abs/2512.22519) | Highlighting / colored masks on the target, often with a frozen VLA | arXiv | Evidence that overlays help **when trained for**. Our NOTES show an untrained overlay hurts fine-tuned Comet (6/20 S->F). |
| **MolmoAct** (Ai2, 2025) [2508.07917](https://arxiv.org/abs/2508.07917) | Predicts depth tokens and a **2D visual trace** before actions. The user can edit the trace to steer. | [allenai/molmoact](https://github.com/allenai/molmoact) | Built-in visual steerability interface (see Part 3). |
| **Magma** (Microsoft, CVPR'25) [2502.13130](https://arxiv.org/abs/2502.13130) | Pretrained with Set-of-Mark / Trace-of-Mark, so it reads numbered marks natively | [microsoft/Magma](https://github.com/microsoft/Magma) | Mark-based referent selection is in-distribution for it. |
| RT-Trajectory [2311.01977](https://arxiv.org/abs/2311.01977); HAMSTER [2502.05485](https://arxiv.org/abs/2502.05485); TraceVLA [2412.10345](https://arxiv.org/abs/2412.10345); PEEK (2025, VLM predicts path plus task-relevant mask; **UNVERIFIED** details) | Sketched or VLM-drawn 2D trajectories / masks condition a low-level policy | papers | "Wide interface" designs: a higher level draws, a lower level executes. |
| **RoboPoint** (Yuan et al., CoRL'24) [2406.10721](https://arxiv.org/abs/2406.10721) | VLM fine-tuned to output affordance **points** from language | [robo-point.github.io](https://robo-point.github.io/) | Could *produce* our annotation automatically (language -> point -> policy). |
| MOKA [2403.03174](https://arxiv.org/abs/2403.03174), PIVOT [2402.07872](https://arxiv.org/abs/2402.07872), ReKep [2409.01652](https://arxiv.org/abs/2409.01652) | Mark-based visual prompting of VLMs for keypoints/constraints | papers | Zero-shot baselines for target choice. |
| **OK-Robot** (Liu et al., 2024) [2401.12202](https://arxiv.org/abs/2401.12202) | Modular: open-vocab detector (OWL-ViT/CLIP) + AnyGrasp + nav. 58.5% in real homes. | [ok-robot.github.io](https://ok-robot.github.io/) | Modular baseline: "choose by perception, act by primitive". Answers whether an end-to-end policy is needed at all. |
| **GraspGPT** (Tang et al., RA-L'23) [2307.13204](https://arxiv.org/abs/2307.13204) | LLM semantic knowledge for task-oriented grasping of novel objects | paper | Language-conditioned grasp choice. |
| **Manipulate-Anything** (Duan et al., CoRL'24) [2406.18915](https://arxiv.org/abs/2406.18915) | VLM-driven automatic demo generation (sub-goals, verification, retries) | [robot-ma.github.io](https://robot-ma.github.io/) | Automated data generation without privileged state. We have privileged state, so scripted generation is simpler. |
| VIOLA [2210.11339](https://arxiv.org/abs/2210.11339), GROOT (Zhu, CoRL'23) [2310.12590](https://arxiv.org/abs/2310.12590) | Object-proposal / object-centric 3D representations for BC | papers | Older object-centric BC that is robust to distractors. |

---

## Part 3: Models

Memory figures: openpi README says LoRA fine-tune needs > 22.5 GB and full fine-tune > 70 GB (pi0 / pi0.5). We
**already fine-tune pi0.5 on the 3090** (ft-cont runs, prefix stop-grad, bs32; NOTES.md).

| Model | Params | Inputs (visual prompt / mask / point?) | Fine-tune memory | Weights / license | BEHAVIOR / R1Pro support | Why interesting for steerability |
|---|---|---|---|---|---|---|
| **pi0.5** (openpi) [blog](https://www.physicalintelligence.company/blog/pi05), [openpi](https://github.com/Physical-Intelligence/openpi) | ~3.3B (PaliGemma 3B + action expert) | Multi-cam RGB + text + state. Prompts only via drawn overlays. Pretrained with subtask text, so it supports hierarchical prompts. | 3090 OK with stop-grad / LoRA (done). Full FT on the cluster. | Open, Apache-2.0 | **Official baseline** ([wensi-ai/openpi](https://github.com/wensi-ai/openpi) `behavior` branch). 2025 winners: Comet [2512.10071](https://arxiv.org/abs/2512.10071), 1st place [2512.06951](https://arxiv.org/abs/2512.06951). | Our main model. All infra exists. Point-VLA shows drawn boxes work on the pi0 family. |
| **pi0** / **pi0-FAST** | ~3.3B | Same. FAST = autoregressive DCT tokens. | Same as pi0.5. FAST inference is slower. | Apache-2.0 | Via openpi (needs a config) | pi0 is the weaker base. FAST's token interface would allow language-model-style logit steering (**speculative**). Low priority. |
| **GR00T N1.7** [HF](https://huggingface.co/nvidia/GR00T-N1.7-3B), [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) (N1.5/N1.6 predecessors) | ~3B | RGB + text + state, embodiment-specific heads. No native marks. | NVIDIA: >= 40 GB for default tuning (projector + DiT head), 80 GB with LLM/vision tuning. Community claims 18 GB on a 4090 ([gr00t-bonsai](https://github.com/hly000/gr00t-bonsai), **UNVERIFIED**). **Cluster.** | NVIDIA Open Model License (forum reports a conflicting non-commercial LICENSE file) | **Official 2026 baseline** ([wensi-ai/Isaac-GR00T](https://github.com/wensi-ai/Isaac-GR00T)) with a provided radio checkpoint (docs/challenge/baselines.md) | Second architecture family at the same task. The frozen-VLM default tuning is interesting for the forgetting question. |
| **SmolVLA** [2506.01844](https://arxiv.org/abs/2506.01844) | ~450M | RGB + text + state | Trains comfortably on a 3090 (full FT) | Apache-2.0, LeRobot (lerobot 0.5.2 installed) | None (LeRobot format matches the dataset) | Cheap ablations: many fine-tunes per day (with/without annotation channel, forgetting sweeps). |
| **X-VLA** [2510.10274](https://arxiv.org/abs/2510.10274) | ~0.9B | RGB + text + soft embodiment prompt | 3090 OK | Code Apache-2.0, HF weights (weight license **UNVERIFIED**), in LeRobot | None | Soft prompts per embodiment/task are a cheap "wide interface" mechanism. Prompt tuning should forget less. |
| **OpenVLA / OpenVLA-OFT** [2406.09246](https://arxiv.org/abs/2406.09246), [2502.19645](https://arxiv.org/abs/2502.19645) | 7B | Single (OFT: multi) image + text. OFT+ added **FiLM because the language was being ignored**. | LoRA on 24 GB is tight (**UNVERIFIED**). Cluster preferred. | MIT, Llama-2 base | None; single-arm pretraining | Documented language-ignoring failure, and FiLM as the fix, which is directly relevant to steerability. |
| **MolmoAct** [2508.07917](https://arxiv.org/abs/2508.07917) | 7B | RGB + text -> depth tokens -> **editable 2D trace** -> actions | LoRA (repo); 7B so cluster preferred, 3090 **UNVERIFIED** | Apache-2.0 (cards say research/educational use) | None; single-arm | Native visual steering interface: annotate/edit the trace. Strong candidate for "wide interface". |
| **Magma** [2502.13130](https://arxiv.org/abs/2502.13130) | 8B | Image + text, Set-of-Mark / Trace-of-Mark pretraining | Cluster | MIT (**UNVERIFIED**) | None | Reads marks natively. |
| **CogACT** [2411.19650](https://arxiv.org/abs/2411.19650) | ~7B VLM + DiT action module | Image + text | Cluster | MIT | None | VLM-cognition / diffusion-action split, similar to pi0. Lower priority. |
| **DexVLA** [2502.05855](https://arxiv.org/abs/2502.05855) | Qwen2-VL 2B + 1B diffusion expert | Image + text, sub-step reasoning | Cluster (**UNVERIFIED** 24 GB) | Open (**UNVERIFIED** license) | Bimanual demos in paper | Embodiment-curriculum recipe. |
| **RDT-1B** [2410.07864](https://arxiv.org/abs/2410.07864) | 1.2B | Multi-cam RGB + text (T5) + unified 128-d action space | 3090 borderline (**UNVERIFIED**) | MIT | Bimanual focus (ALOHA) | Bimanual unified action space fits R1Pro arms. Weak language grounding reported. |
| **Octo** [2405.12213](https://arxiv.org/abs/2405.12213) | 27M / 93M | RGB + **goal image** or text | Trivial on a 3090 | MIT | None | Goal-image conditioning is a visual target interface. A cheap baseline. |
| Galaxea **G0** (2025) [2509.00576](https://arxiv.org/abs/2509.00576) (**UNVERIFIED** id) | ~3B (**UNVERIFIED**) | RGB + text, trained on Galaxea R1-family data | **UNVERIFIED** | Open weights claimed (**UNVERIFIED**) | **Same robot vendor** (R1 Lite) | Possibly the best-matched pretraining embodiment for R1Pro. Worth checking. |
| InternVLA-M1 (2025) | ~4B (**UNVERIFIED**) | Spatial grounding pretraining (points/boxes) before action | **UNVERIFIED** | Open (**UNVERIFIED**) | None | Grounding-first VLA, so referents are in-distribution. |
| **CyberWAM** (Xiaomi, have weights) | Wan2.2-5B-based WAM (see LITERATURE.md) | RGB + text, imagined video | Inference fits. Fine-tune: cluster. | Mentor-provided | **Trained on BEHAVIOR 2026**; 17/20 on our radio pairs | Best radio skill. Ignores hand instructions and is prompt-brittle (NOTES). A strong "is it steerable?" subject. |
| **Fast-WAM** [2603.16666](https://arxiv.org/abs/2603.16666) | Wan2.2-TI2V-5B | RGB + text, one forward pass, no test-time video | Cluster (5B video DiT) | MIT, [code](https://github.com/yuantianyuan01/FastWAM), LeRobot `policy.type=fastwam` | None (Galaxea co-authors) | Claims video-prediction training, not imagination, gives the gains. Compare with CyberWAM's steerability. |
| **Cosmos Policy** [2601.16163](https://arxiv.org/abs/2601.16163) | Cosmos-Predict2(.5)-2B | RGB + text, latent-frame actions + values, optional planning | 2B, so possibly 3090 with care (**UNVERIFIED**); cluster safer | Code/weights released ([page](https://research.nvidia.com/labs/dir/cosmos-policy/)); license **UNVERIFIED** | None | Built-in value head + planning = a natural **test-time steering hook** (rank candidate chunks by a target-conditioned value). |
| Genie Envisioner (AgiBot, 2025) [2508.05635](https://arxiv.org/abs/2508.05635); Vidar [2507.12898](https://arxiv.org/abs/2507.12898); UniPi [2302.00111](https://arxiv.org/abs/2302.00111) | video diffusion + action decoder / inverse dynamics | 2B-14B | Cluster | GE: open code (**UNVERIFIED** weights); Vidar **UNVERIFIED**; UniPi: no official weights | None | Background for WAMs. Lower priority than CyberWAM / Fast-WAM / Cosmos Policy. |

---

## Part 4: Recommendations

### (a) Ranked task setups for "object-choice with visual annotation"

**1. "Turn on the annotated appliance" (radio-family extension). Recommended first.**
- Scene: the radio table in house_double_floor_lower (existing instances). Place K = 2-4 togglable devices from radio,
  table_lamp, laptop, loudspeaker and desk_phone (all have `togglebutton`) at sampled table poses.
  Target = one device. Prompt = generic text ("turn on the highlighted device") plus an outline/box on the target in
  the head camera (box beat masks in Point-VLA; we already have `augment.box_radio` / `outline_radio`).
- Data: (i) the 200 + 200 human radio demos with the radio annotated (target = radio, distractors absent). (ii)
  Scripted PressAssist demos generalized to any togglebutton link. Use a fixed pre-press base pose (MoMaGen-style
  reachability sampling) to avoid the clutter/approach failures (5/30 today). (iii) Optional MimicGen-style
  retargeting of the human press segment onto another device's button pose.
- Why first: the infrastructure exists (eval, perturbations, recorder, Comet/CyberWAM/pi0.5 baselines on the radio).
  The goal check is a single `toggled_on` predicate. Choice errors are unambiguous: the wrong device turns on.
- Steerability metric: build **paired episodes, same scene and seed, with target in {A, B, C}**. Measure **referent
  accuracy** (first object contacted / toggled == annotated), task success on the annotated object, a
  **choice-swap rate** (does the policy's choice change when only the annotation changes?) and **wrong-object
  activations**. Controls: no annotation (which object is the default?), annotation on a non-togglable object,
  text-only reference ("the lamp"), annotation vs conflicting text. Use >= 20 pairs per condition (protocol in
  NOTES). McNemar on paired outcomes.

**2. "Put the annotated fruit in the bin" (composting_waste / picking_up_trash in Rs_int; apple variant).**
- Scene: Rs_int countertop (composting_waste instances) with half_banana, half_pomegranate, plus apple / lemon /
  pear / can distractors. Target annotated. Goal `inside(target, ashcan)` and nothing else moved inside.
- Data: 200 human composting_waste demos (2026). Scripted pick-and-place for R1Pro (new code: grasp pose from the
  object AABB, IK as in PressAssist). Optionally use the `my_franka` Rs_int apple pipeline first for a fast,
  off-embodiment pilot with dense object-choice data (thousands of episodes per day at 41 env-steps/s).
- This is the mentors' "apple" example literally. Grasping is harder than pressing, so expect lower scripted yield.

**3. Skill-segment mining across tasks ("one policy, wide interface", hard plus simple).**
- Use the 2026 skill annotations (270k segments; "pick up from", "place in", "turn on switch", ...). Re-render the
  referent's `seg_instance_id` via raw-HDF5 replay (`replay_obs.py`) and annotate it. Train on short segments with
  "skill verb + visual referent" prompts, mixed with full-task demos (e.g. organizing_art_supplies,
  outfit_a_basic_toolbox, picking_up_trash).
- Tests "fine-tune on hard tasks without forgetting simple ones": evaluate atomic "pick the annotated X" episodes
  before and after a hard-task fine-tune.
- Costs: replay rendering time and disk (each task's raw HDF5 is ~14 GB on average; **UNVERIFIED** per task). It also
  depends on annotations naming object instances (**UNVERIFIED**).

### (b) Ranked models and compute plan

1. **pi0.5 (openpi)**. Primary. 3090: LoRA / prefix-stop-grad fine-tunes on setup 1 (already working). Cluster: full
   fine-tune with annotation augmentation, mixing radio, multi-appliance and skill segments. Then compare "box overlay
   in pixels" against a ControlVLA-style zero-init mask branch.
2. **CyberWAM** (inference on the 3090; fine-tune on the cluster), with **Fast-WAM / Cosmos Policy** as the open WAM
   alternatives on the cluster. This is the WAM-vs-VLA steerability question. Cosmos Policy's value head is a
   test-time steering hook.
3. **GR00T N1.7** on the cluster (official baseline, radio checkpoint provided): second architecture. Its default
   frozen-backbone tuning tests forgetting.
4. **SmolVLA / X-VLA** on the 3090 for fast ablation sweeps (annotation format, data mix, forgetting curves).
   Treat the results as indicative, not as headline results.
5. Optional: **MolmoAct** (cluster) as the "native visual-trace interface" comparison.

GPU-sharing rules still apply (MedGemma ~9 GB). Isaac Sim at 224 px takes ~5.6 GB and the pi0.5 server ~8 GB, so
evaluation fits next to MedGemma but training does not. Train on the cluster or when the GPU is free.

### (c) Risks

- **Prior art is close**: Point-VLA (box prompts on pi0), VP-VLA and ControlVLA already show visual referents for
  VLAs. Our novelty must be in (i) steerability *retained after task fine-tuning* and the forgetting trade-off, (ii)
  mobile bimanual long-horizon BEHAVIOR, (iii) WAM vs VLA comparison, (iv) test-time-only steering.
- **Shortcut learning**: if the target is always the radio or always at one position, the policy ignores the
  annotation (LIBERO-PRO-style). Randomize target identity *and* position, and include paired same-scene,
  different-target data during training.
- **Scripted demo yield**: the radio generator got 5/30 in clutter and 0/30 with the occluder. Base approach is the
  bottleneck. Without collision-aware navigation (curobo not installed), dense generation may be slow. Use fixed
  approach poses or MoMaGen.
- **Scripted vs human action distribution**: mixing scripted IK demos with teleop demos can shift the action
  statistics (seen before: the torso4 |z| ~ 600 bug). Re-check norm stats.
- **Segmentation in the live sim**: `seg_semantic` segfaults here. Verify that `seg_instance_id` works, or use
  pose-projected boxes at evaluation time.
- **Untrained overlays hurt** fine-tuned policies (Comet 6/20 S->F with a thin outline). Annotation must be present at
  training time, including in "simple" data, or the interface will not exist.
- **Compute**: 7B models, GR00T and the WAMs need the cluster. Training on the 3090 conflicts with sharing the GPU.
- **Eval cost**: >= 20 paired rollouts x K targets x conditions. At ~72 s demos and 1-3k-step rollouts this is
  hours per cell. Budget accordingly (headless, 224 px).
- Many model facts above (G0, InternVLA-M1, licenses, 24 GB fits) are **UNVERIFIED**. Check before committing.
