# Lit survey A: Visual-annotation conditioning and inference-time steering of robot policies

Written 2026-12-04. Scope: (1) policies conditioned on visual annotations or visual prompts, (2) steering at inference time without retraining, (3) evidence that the SAME scene with a DIFFERENT annotation produces DIFFERENT behavior.

How the entries were checked:
- Every arXiv ID below was checked against the arXiv API (the title matches the ID).
- Numbers marked **[v]** were read from the abstract, project page or paper during this survey.
- Numbers marked **[m]** are from memory of the paper or abstract and were not re-read. Treat them as approximate.
- Anything I could not confirm is marked **UNVERIFIED**.

Our setting, for the "relevance" column:
- pi0.5 via openpi. Per the openpi README, LoRA fine-tuning needs about 22.5 GB, which only just fits one RTX 3090 (24 GB). Full fine-tuning needs 70 GB or more, so it goes on Slurm.
- CyberWAM (a Wan2.2 video model plus an action expert).
- BEHAVIOR / OmniGibson gives ground-truth instance segmentation, object poses and EE poses on every frame. It can also hide or remove objects to make perfect counterfactual images.
- Task: R1Pro turning on the radio. Failure modes: clutter and occlusion, instruction blindness, prompt brittleness.

---

## 0. Background: why our negative results are expected

| Paper | Finding | Link |
|---|---|---|
| LIBERO-Plus (Fei et al., 2025; CVPR'26) | VLAs are "largely insensitive to language variations", and further tests show they "tend to ignore language instructions completely". Camera and initial-state shifts take them from 95% to under 30% **[v]**. | [2510.13626](https://arxiv.org/abs/2510.13626) |
| LIBERO-PRO (Zhou et al., 2025) | Corrupting instructions with nonsense tokens leaves trajectories almost unchanged, which points to memorization. Success goes from over 90% to 0% under their generalized perturbations **[v]**. | [2510.03827](https://arxiv.org/abs/2510.03827) |
| Follow-ups (2026) | Most LIBERO suites do not need the instruction, so "robustness to rewording" really means the instruction is ignored. Instruction perturbations cost 14-50 points across 10 VLAs **[v, secondary]**. | [2610.10526](https://arxiv.org/abs/2610.10526), [2610.19438](https://arxiv.org/abs/2610.19438) (both UNVERIFIED beyond the search snippet) |

**Takeaway.** Any conditioning channel (language, box, mask or trace) will be ignored if the training data can be solved without it. Our pi0.5 is instruction-blind because single-task radio data never needs the instruction. **A visual annotation added during fine-tuning will meet the same fate unless the training scenes are ambiguous**: several candidate objects, where only the annotation says which one to act on. This is the single most important design rule from this survey.

A second pattern explains why our test-time box outline failed:
- **Additive marks drawn at test time on a policy never trained with them do not work.** VP-VLA and Point-VLA had to train with the marks, and VP-VLA added an auxiliary grounding loss.
- **Subtractive edits that remove distractors work zero-shot**: BYOVLA, ARRO, PEEK masks, OBEYED. The image moves toward the training distribution rather than away from it.

---

## 1. Policies conditioned on visual annotations or visual prompts

### 1a. Target selection: box, point or mask tells the policy WHICH object (closest to the mentors' ask)

| Paper | Idea | Signal | Train / Infer | Base model | Annotation source | Steerability evidence | Code | Relevance to us |
|---|---|---|---|---|---|---|---|---|
| **Point-VLA** "Point What You Mean" (Yu et al., Dec 2025) [2512.18933](https://arxiv.org/abs/2512.18933), [project](https://yuhang-harry.github.io/Point-VLA/) | Co-train one VLA on text-only and on text-plus-box instructions. One policy, two interfaces. | Bounding box drawn on the **first-frame** overhead image | Train (co-training, text:visual about 1:0.42 in the config, "1:1" in the text) | **pi0.5** (20k steps per task); also pi0 and a humanoid | Automatic: Gemini ER-1.5 looks at 20 frames and 3 cameras, finds the key grasp moment and outputs a box. 92% correct on a 50-episode human check **[v]** | Text VLA vs Point-VLA **[v]**: clutter picking 43.3 vs 94.3; unseen objects 57.5 vs 92.5; egg pick 10 vs 86.7. **No controlled same-scene, different-box test.** About 2 h of demos per scene across 12 scenes. | No code found (project page only) | **Most directly reusable recipe.** Same backbone and openpi-style fine-tune. We can replace the Gemini labelling with ground-truth segmentation, and draw on every frame because our head camera moves. |
| **VP-VLA** (Wang et al., Mar 2026) [2603.22003](https://arxiv.org/abs/2603.22003), [project](https://visualprompt-vla.github.io) | A System-2 planner (Qwen3-VL-4B) picks the target and the place region and draws them. The System-1 VLA acts on the marked image. | Crosshair on the target centroid, box on the placement region; overhead view | Train, **plus an auxiliary grounding loss**: predict box/point as JSON tokens on key frames only, λ=0.1, gradient into the VLM only | QwenOFT (OpenVLA-OFT with Qwen3-VL-4B) | SAM3 masks from the planner's target names | RoboCasa 53.8 vs 48.8; SimplerEnv 58.3 vs 50.0 (pi0.5 baseline 57.1); real "egg colour" OOD colour 75 vs 29 **[v]**. Ablation: one point marker is worse than crosshair plus box, and overlay on the main RGB is worse than a dedicated view **[v]**. | UNVERIFIED | The **auxiliary grounding loss is the trick that keeps the policy from ignoring the overlay**. Cheap to add as a co-training target in openpi (pi0.5 already co-trains on VLM tokens). |
| **MOO** (Stone et al., CoRL'23) [2303.00905](https://arxiv.org/abs/2303.00905), [project](https://robot-moo.github.io/) | Replace RT-1's text object embedding with an object-location mask from an open-vocabulary VLM detector. | Object location mask (point-like) as an extra image channel | Train | RT-1 | OWL-ViT detections at train and test time | About 79% on never-seen objects; works with **finger pointing** and GUI clicks as the input **[v]** | No | Earliest clean "mask channel selects the object" result. The mask is identical for seen and unseen objects, which drives generalization. |
| **ROCKET-1** (Cai et al., CVPR'25) [2410.17856](https://arxiv.org/abs/2410.17856), [code](https://github.com/CraftJarvis/ROCKET-1) | The low-level policy takes observation plus a **segmentation mask of the object to interact with** plus the interaction type. GPT-4o, Molmo points and SAM-2 supply the mask at test time. | Per-frame mask (SAM-2 tracked) | Train | Transformer-XL policy (Minecraft) | **Backward trajectory relabelling**: find the interaction frame, then propagate the mask backwards with SAM-2 | +76% absolute on open-world interaction **[v]**. Masks select different targets in the same view (qualitative). | Yes, with weights | Strongest "mask as the interface between VLM and policy" evidence. Its backward relabelling is exactly what our ground-truth segmentation gives for free. |
| **RoboGround** (Huang et al., CVPR'25) [2504.21530](https://arxiv.org/abs/2504.21530), [project](https://robo-ground.github.io/) | Grounded VLM (GLaMM) outputs target and placement masks. Masks are fed in at channel level and through a "Grounded Perceiver" whose object queries attend only to masked patches. | Target and placement masks | Train | Custom policy (GR-1 style) | Simulated pipeline: 24k demos, 112k instructions, 176 Objaverse categories in RoboCasa **[v, secondary]** | Large gains on unseen objects and reasoning-heavy instructions (about 2x on unseen classes, secondary source) | Project page | Shows mask injection at the **patch level** (attention restriction) as well as channel concatenation. That is relevant if overlays alone get ignored. |
| **Bring My Cup! / VAP** (Dec 2025) [2512.20014](https://arxiv.org/abs/2512.20014), [project](https://vap-project.github.io) | Training-free: detect the user's specific instance (reference images, open-vocabulary detection, embedding match), **highlight it visually and rewrite the instruction**, then pass it to a frozen VLA. | Highlight overlay plus instruction rewrite | Inference | Frozen generalist VLAs (base not stated on the abstract page) | Detector and reference images | Better success **and correct-object rate** than generic policies on Personalized-SIMPLER / VLABench and real robots (numbers UNVERIFIED) | UNVERIFIED | A training-free highlight works on a *generalist* model that still reads language. Probably not on our instruction-blind fine-tune (consistent with our failed outline). |
| **OBEYED-VLA** (Vo et al., Dec 2025) [2512.22519](https://arxiv.org/abs/2512.22519) | Perception front end: segment objects, have a VLM pick task-relevant ones across views, emphasize geometry (depth) of the selected objects, feed the result to a pretrained VLA. | Object-centric masked RGB/depth | Train on clean single-object demos; robust at test | pi0 (per search summary; abstract does not name it) | Segmenter plus VLM selection | Claims large robustness gains for distractors, **absent-target rejection** and background shift (numbers UNVERIFIED) | Placeholder page | Train clean, test cluttered, with masking. Fits BEHAVIOR well. |
| **CrayonRobo** [2505.02166](https://arxiv.org/abs/2505.02166) | Object-centric colour-coded prompts on the image (contact point, direction) condition a VLA. | Drawn keypoint / arrow prompts | Train | VLA (details UNVERIFIED) | UNVERIFIED | UNVERIFIED | UNVERIFIED | Same family as RT-Affordance. |
| **Interleave-VLA** [2505.02152](https://arxiv.org/abs/2505.02152) | Instructions as interleaved image and text (crops of the target object, sketches, web images). | Image crops / sketches inside the prompt | Train | Adapts existing VLAs (pi0, OpenVLA per memory **[m]**) | Auto-generated from OXE with segmentation | Reported about 2-3x better zero-shot to unseen objects **[m]** | Yes **[m]** | "Wide interface": the target is given as an image token rather than overlaid pixels. |
| **VIMA** (Jiang et al., 2022) [2210.03094](https://arxiv.org/abs/2210.03094) | Multimodal prompts with object image crops for tabletop tasks. | Object crops in the prompt | Train | Transformer, object tokens | Scripted sim | Systematic generalization levels | Yes | Classic precedent for "wide interface" with object tokens. |

### 1b. Trajectory / trace / affordance conditioning (HOW to move, sometimes WHICH object)

| Paper | Idea | Signal | Train / Infer | Base | Annotation source | Steerability evidence | Code | Relevance |
|---|---|---|---|---|---|---|---|---|
| **RT-Trajectory** (Gu et al., ICLR'24) [2311.01977](https://arxiv.org/abs/2311.01977) | Condition on a 2D/2.5D gripper-path sketch drawn over the first image. | Trajectory sketch (colour encodes time and height) | Train | RT-1 | **Hindsight**: project recorded EE positions into the image. At test: human drawing, VLM/LLM code, or human video. | Unseen tasks about 67% vs about 29% for language RT-1 (and lower for RT-2) **[m]**. Different sketches in the same scene give different motions (qualitative). | No | Hindsight traces come straight from our EE poses and camera intrinsics, so labelling is trivial. 2D only; mobile base complicates it. |
| **RT-Sketch** (Sundaresan et al., 2024) [2403.02709](https://arxiv.org/abs/2403.02709) | Goal given as a hand-drawn sketch of the final scene. | Goal sketch | Train | RT-1 | A GAN turns goal images into sketches | About the same as goal images normally; **more robust than language under ambiguity and distractors** **[m]** | No | Goal-sketch interface. Less relevant to "press the radio" than masks are. |
| **RT-Affordance** [2411.02704](https://arxiv.org/abs/2411.02704) | Hierarchy: predict affordance plan (key EE poses projected on the image), then a policy conditioned on it. | Projected key poses | Train | RT-2 style | Hindsight plus web affordance data | Over 50% gain vs language conditioning on novel tasks **[m]** | No | Key-pose overlays (for example "grasp/press point") are a natural interface for pressing a button. |
| **TraceVLA** (Zheng et al., ICLR'25) [2412.10345](https://arxiv.org/abs/2412.10345), [code](https://github.com/umd-huang-lab/tracevla) | Overlay CoTracker point trails of the recent motion history on the image ("what has moved"). | Visual trace of the past | Train (150k-trajectory fine-tune) | OpenVLA 7B; 4B Phi-3 variant | Automatic (CoTracker) | +10% SimplerEnv, 3.5x real **[m]** | Yes | Trace = **history** (helps with partial observability). Not a steering signal. |
| **LLARVA** [2406.11815](https://arxiv.org/abs/2406.11815) | Vision-action instruction tuning with **2D EE trace prediction** as an auxiliary output. | Predicted trace (aux) | Train | LLaVA-style | 8.5M image-trace pairs from OXE (automatic) | Better RLBench / real performance **[m]** | Yes | An aux trace target is cheap to add, like VP-VLA's grounding loss. |
| **HAMSTER** (Li et al., ICLR'25) [2502.05485](https://arxiv.org/abs/2502.05485), [project](https://hamster-robot.github.io) | VLM (VILA-1.5-13B, fine-tuned) predicts a 2D path with gripper open/close. The path is drawn on the image and fed to a small 3D policy (RVT-2, 3D-DA). | 2D path overlay | Train both levels | VILA + RVT-2/3DDA | Path data from sim (RLBench), real, and off-domain sources; low-level from hindsight EE projection | About +20% abs over OpenVLA; about 50% relative over the base low-level policy across 7 generalization axes **[m]** | Yes | Template for "VLM decides, low-level follows the drawing". The low-level gets clutter robustness from the path. |
| **PEEK** (Zhang et al., Sep 2025) [2509.18282](https://arxiv.org/abs/2509.18282), [code](https://github.com/peek-robot/peek) | Fine-tuned VLM outputs (i) an EE path ("what to do") and (ii) **task-relevant masks ("where to look")**. Path drawn, irrelevant regions masked, on the image of ANY RGB policy. | Path plus mask overlay | Train the policy on PEEK-annotated images; VLM at low frequency | Policy-agnostic; **pi0** and ACT integrations released | Auto labelling via point tracking over 20+ datasets, 9 embodiments | 41.4x real for a sim-trained 3D policy; **2-3.5x for VLAs**; 535 real evaluations, 17 variations **[v]** | Yes, with **pi0 integration** | **Very relevant.** Mask plus path with existing pi0 code. In BEHAVIOR we skip the VLM: masks and paths from ground truth at train time, VLM or ground truth at test. |
| **MolmoAct** (Lee et al., Ai2, 2025) [2508.07917](https://arxiv.org/abs/2508.07917), [blog](https://allenai.org/blog/molmoact) | "Action reasoning": predict depth tokens, then a **visual trace**, then actions. Users can **edit or sketch the trace** to steer. | Trace (predicted or user-supplied, 1-5 points) | Train (pretrain plus fine-tune) | Molmo 7B | Auto traces from point tracking | **Explicit steerability test** **[v]**: ambiguous two-bowl task, steer to the "other" bowl. Trace steering 0.75 vs open-language steering 0.42 (MolmoAct) vs 0.13 (pi0-FAST language), staged progress score, 15 trials, N=10 users. Weak on depth motion and under arm occlusion. | Yes (weights, data) | **Best published protocol for measuring steerability** (same scene, alternative target, score whether the policy follows). Copy it. |
| **Embodied CoT (ECoT)** (Zawalski et al., CoRL'24) [2407.08693](https://arxiv.org/abs/2407.08693) | VLA reasons through plan, subtask, **object bboxes**, gripper position, then acts. Humans can correct by editing the reasoning. | Text reasoning with boxes and points | Train | OpenVLA | Auto (Grounding DINO, SAM, Gemini) | +28% over OpenVLA on generalization; edits change behavior (qualitative) **[m]** | Yes | An intermediate box as a *predicted* token gives a hook for overrides. Slow at inference. |
| **CoT-VLA** (Zhao et al., CVPR'25) [2503.22020](https://arxiv.org/abs/2503.22020) | Predict a subgoal image (visual chain of thought), then an action chunk. | Generated goal image | Train | VILA-U 7B | Future frames from demos | +17% real, +6% sim **[m]** | Yes **[m]** | Conceptually close to CyberWAM (the video model imagines). A goal-image override would be the steering hook. |
| **Magma** (Microsoft, 2025) [2502.13130](https://arxiv.org/abs/2502.13130) | Pretraining with Set-of-Mark (numbered marks on actionable objects) and Trace-of-Mark (future traces). | SoM / ToM | Train | 8B multimodal | Auto (detectors, CoTracker) | Strong spatial and robot transfer **[m]** | Yes | SoM is a mark-selection interface ("act on mark 3"). |
| **MOKA** [2403.03174](https://arxiv.org/abs/2403.03174), **PIVOT** [2402.07872](https://arxiv.org/abs/2402.07872), **RoboPoint** [2406.10721](https://arxiv.org/abs/2406.10721), **RoboRefer** [2506.04308](https://arxiv.org/abs/2506.04308) | A VLM outputs keypoints / waypoints / points from marked images (MOKA, PIVOT zero-shot; RoboPoint, RoboRefer fine-tuned on synthetic spatial data). | Points | Inference (VLM), with a scripted or motion-planned low level | GPT-4V / VLMs | Synthetic, procedural | Zero-shot manipulation; RoboPoint beats GPT-4o on spatial affordance **[m]** | RoboPoint, RoboRefer yes | Candidate **upstream annotator** (who draws the box). In BEHAVIOR, ground truth replaces them for training and diagnosis. |
| **A0** [2504.12636](https://arxiv.org/abs/2504.12636) | Embodiment-agnostic affordance model: contact point plus post-contact 2D trajectory, then a low-level controller. | Contact point and trajectory | Train | About 1B diffusion transformer **[m]** | About 1M contact points pretrain **[m]** | Real multi-robot results **[m]** | Yes **[m]** | Interface idea for "press here". |
| **ATM** (Wen et al., RSS'24) [2401.00025](https://arxiv.org/abs/2401.00025) | A track transformer predicts future tracks of arbitrary points; the policy is conditioned on the tracks. | Predicted point tracks | Train (tracks learnable from action-free video) | Custom | CoTracker on videos | Large LIBERO gains over video-pretraining baselines **[m]** | Yes | Tracks as an intermediate; less about target selection. |
| **Track2Act** [2405.01527](https://arxiv.org/abs/2405.01527), **Im2Flow2Act** [2407.15208](https://arxiv.org/abs/2407.15208), **Gen2Act** [2409.16283](https://arxiv.org/abs/2409.16283), **Point Policy** [2502.20391](https://arxiv.org/abs/2502.20391) | Learn from web or human video through predicted tracks, object flow, a generated human video, or key points; a robot policy executes them. | Tracks / flow / generated video / keypoints | Train | Various | Video plus trackers | Cross-embodiment generalization (Gen2Act about +30% abs on unseen object types **[m]**) | Mostly yes | Relevant to **CyberWAM**: video-generation-conditioned control. Gen2Act and This&That show the video model is the steering surface. |
| **This&That** [2407.05530](https://arxiv.org/abs/2407.05530) | Video generation conditioned on **language plus pointing gestures** ("put *this* there"), then a policy on the generated video. | 2D points on the first frame | Train | Video diffusion plus BC | Auto tracked | Removes language ambiguity in multi-object scenes **[m]** | Yes **[m]** | **The direct analogue for CyberWAM**: condition the Wan video model on a target point or mask instead of a fixed phrase. |
| **Goal-image conditioning**: GCBC / Octo [2405.12213](https://arxiv.org/abs/2405.12213), GRIF [2307.00117](https://arxiv.org/abs/2307.00117), SuSIE [2310.10639](https://arxiv.org/abs/2310.10639), UniPi [2302.00111](https://arxiv.org/abs/2302.00111) | Goal or subgoal image as the task spec. | Goal image | Train | Various | Hindsight (future frames) | Goal images often beat language on precise target specification **[m]** | Yes | "Radio on" is a tiny visual change, so goal images are a weak spec for our task. |

### 1c. Distractor removal / focus via image edits (subtractive)

| Paper | Idea | Train / Infer | Base | Evidence | Code | Relevance |
|---|---|---|---|---|---|---|
| **BYOVLA** "Run-time observation interventions" (Hancock, Ren, Majumdar, 2024) [2410.01971](https://arxiv.org/abs/2410.01971) | A VLM proposes task-irrelevant regions. Perturb each one and measure the policy's action sensitivity. **Inpaint the sensitive distractors away** before the image reaches the policy. | **Inference only** | Octo, OpenVLA | About 20-40% abs recovery under distractors and background shifts **[m]** | UNVERIFIED (project page irom-lab) | **Directly testable now** on our clutter failures. In sim we can *literally hide* distractor objects (no inpainting artefacts) for an oracle upper bound, then try a real inpainter. |
| **ARRO** (Mirjalili et al., 2025) [2505.08627](https://arxiv.org/abs/2505.08627), [project](https://augmented-reality-for-robots.github.io/) | Open-vocabulary segmentation keeps only gripper and target objects, pasted on a structured virtual grid background. | Train **and** test with the same preprocessing | Diffusion Policy; also Octo, OpenVLA, pi0 | Beats vanilla DP and plain masking under domain shift **[v, qualitative]** | Project page | Train-and-test masking. Ground-truth segmentation makes it trivial. Risk: loses obstacles needed for navigation and collision. |
| **PEEK masks** (above), **OBEYED** (above), **LiLo-VLA** [2602.21531](https://arxiv.org/abs/2602.21531) | Mask or erase the background (LiLo: random background erasing during training; removing it dropped 69% to 48% **[v]**). | Train | OpenVLA-OFT, pi0.5 (real) | as listed | | Cheap augmentation in our fine-tune |
| **GreenAug** [2407.07868](https://arxiv.org/abs/2407.07868), **RoboEngine** [2503.18738](https://arxiv.org/abs/2503.18738) | Background replacement (chroma key / robot segmentation plus generated backgrounds) as augmentation. | Train | Various | Scene generalization gains **[m]** | RoboEngine yes | Ground-truth segmentation lets us do this perfectly in BEHAVIOR (swap rooms, add or remove clutter). |
| **OTTER** [2503.03734](https://arxiv.org/abs/2503.03734) | Frozen CLIP; select visual tokens aligned with the language. | Train | Custom VLA | Zero-shot to novel objects **[m]** | Yes | Architectural; would need language to matter. |

---

## 2. Steering at inference time (no retraining of the base policy)

| Paper | Steering signal | Mechanism | Base | What it needs | Evidence | Code | Relevance |
|---|---|---|---|---|---|---|---|
| **ITPS** (Wang et al., ICRA'25) [2411.16627](https://arxiv.org/abs/2411.16627), [project](https://yanweiw.github.io/itps/) | User **point, sketch** or physical correction | Bias diffusion sampling toward the user input. Six samplers compared; **stochastic sampling** (guided MCMC-like) gives the best alignment vs distribution-shift trade-off. | Diffusion Policy | Nothing beyond the policy | Measures **alignment** (did it go where the user pointed) against **constraint violation / task failure**. Explicitly shows that naive guidance pushes the policy out of distribution. | Yes **[m]** | Same-scene steering by a point. Directly applicable to pi0.5's flow head (cost = distance of the predicted EE path to the target point). |
| **DynaGuide** (Du & Song, NeurIPS'25) [2506.13922](https://arxiv.org/abs/2506.13922), [code](https://github.com/MaxDu17/DynaGuide) | Goal or avoid observations (images) | Gradients of a separately trained latent dynamics model guide the denoising | Diffusion policy; also off-the-shelf real policy | Train a dynamics model on the same data | 70% steering success on CALVIN articulated tasks; **5.4x over goal-conditioning** with low-quality objectives; 40% on a behavior in 1% of the data **[v]** | Yes | "Steer toward the radio (not the distractor)" by goal-image guidance. Needs a dynamics model on our data. Shows guidance can reach rare modes. |
| **V-GPS** (Nakamoto et al., CoRL'24) [2410.13816](https://arxiv.org/abs/2410.13816) | Learned Q-value | Sample K actions, pick the argmax-Q (re-ranking) | Octo, RT-1-X, OpenVLA (black box) | Offline-RL Q-function (Cal-QL) on robot data | Consistent gains across 5 generalists; about +82% relative real **[m]** | Yes | Our best-of-N plus simple critic is this. It failed because of **low candidate diversity** (fine-tuned pi0.5 samples collapse) and a weak critic. |
| **RoboMonkey** (Kwok et al., 2025) [2506.17811](https://arxiv.org/abs/2506.17811) | VLM-based action verifier | Sample many actions plus Gaussian perturbation and majority, score with a 7B reward model trained on synthetic action preferences | OpenVLA | Synthetic preference data, serving stack | +25% abs OOD, +9% in-distribution (SIMPLER); +7% LIBERO-Long **[m]** | Yes | Heavier best-of-N. Same diversity caveat. |
| **MG-Select** (Jang et al., ICLR'26) [2510.05681](https://arxiv.org/abs/2510.05681) | No verifier: KL to a "masked-input" reference distribution | Choose the candidate most confident relative to the model run with state/language masked; joint training with condition dropout | pi0-FAST-style autoregressive VLAs **[m]** | Condition-dropout fine-tune helps | +168% relative on RoboCasa (30 demos), +28/35% real ID/OOD **[v]** | UNVERIFIED | Cheap. The masked-reference idea links to TAG and CFG. |
| **TAG** (Zhou et al., Mar 2026) [2603.24584](https://arxiv.org/abs/2603.24584) | Counterfactual **object-erased** observation | **Classifier-free guidance on the flow velocity**: v = v(I_erased) + w·(v(I) − v(I_erased)). Training swaps in the erased view with p=0.1. | **pi0 and pi0.5** | Erased images (Qwen3-VL → Grounding DINO → SAM2 → inpaint; at test a fixed background-only first frame) | pi0.5 VLABench SR 29.4 → 55.4; LIBERO-Plus 81.4 → 86.1-87.2; LIBERO-Long 89.6 → 97.0 **[v]**. Fewer wrong-object grasps (qualitative). | No | **Very relevant.** Same model family. In BEHAVIOR, erased views are free (hide the object). Guidance scale w is a continuous steering knob. Needs a light fine-tune with p=0.1 erased swaps. |
| **VLS** (Feb 2026) [2602.03973](https://arxiv.org/abs/2602.03973), [project](https://vision-language-steering.github.io/webpage/) | VLM-written differentiable reward | Reward gradient guidance plus Feynman-Kac resampling plus diversity, on a frozen diffusion/flow policy | **pi0.5 (LeRobot)**, DP | VLM, no training | LIBERO-PRO 23.7 → 36.8; real +19 pts **[v]** | UNVERIFIED | Training-free guidance on pi0.5. The reward could be "EE approaches the GT radio button pose". |
| **QPILOTS** [2606.14801](https://arxiv.org/abs/2606.14801), **Guided Action Flow** [2607.02092](https://arxiv.org/abs/2607.02092) | Q-critic gradient | Drift correction in the Euler integrator (critic evaluated on the Tweedie clean-action estimate) | frozen pi0.5 (QPILOTS), SmolVLA (GAF) | Train a critic | GAF: 60 → 82.5% nominal, **34.2 → 49.2% under distractors/lighting** **[v]**; QPILOTS beats base on 6/6 LIBERO-90 tasks **[v]** | UNVERIFIED | Gradient-guided successor to our best-of-N. It creates diversity instead of relying on it. |
| **DSRL** (Wagenmaker et al., 2025) [2506.15799](https://arxiv.org/abs/2506.15799), [code](https://github.com/ajwagen/dsrl) | Reward (RL) | RL policy over the **initial noise** of a frozen diffusion/flow policy (steers within the policy's own manifold) | DP and **pi0** (sim and real) | Reward plus online interaction (sample-efficient) | Large sample-efficiency gains; steers pi0 without touching its weights **[m]** | Yes | **Sim gives us rewards.** Noise-space RL on our fine-tuned pi0.5 for clutter. Needs many sim rollouts (Slurm). |
| **Policy Decorator** [2412.13630](https://arxiv.org/abs/2412.13630) | Reward | Residual policy plus controlled exploration, online RL on top of a frozen large policy | BeT, DP, OpenVLA (ManiSkill) **[m]** | Online RL | Near-perfect success on refined tasks **[m]** | Yes | Residual RL for the "last mile" (alternative to our scripted press). |
| **FOREWARN** (Wu et al., RSS'25) [2502.01828](https://arxiv.org/abs/2502.01828), [project](https://yilin-wu98.github.io/forewarn/) | VLM judging imagined outcomes | Sample candidate plans, roll out in a latent world model, have a VLM narrate and select | DP plus DreamerV3-style WM plus LoRA Llama-3.2-11B-V | Train WM plus VLM alignment | 0.6-0.8 vs 0.1-0.5 base on 3 real tasks **[v, secondary]** | Yes **[m]** | **CyberWAM already is a world model.** Its imagined video could be scored (does the video show the target radio being pressed?). |
| **Hume** [2505.21432](https://arxiv.org/abs/2505.21432) | Learned value | Value-guided "System-2" candidate selection inside a pi0-style VLA | pi0-based | Train value head | Beats pi0 on LIBERO/SIMPLER/real **[m]** | Yes **[m]** | Built-in best-of-N with a value head. |
| **Mechanistic steering** (Häon et al., CoRL'25) [2509.00328](https://arxiv.org/abs/2509.00328), [project](https://vla-mech-interp.github.io/) | Activation edits | Project FFN activations onto the token basis; amplify semantic directions (speed, direction) | **pi0**, OpenVLA | Nothing | Zero-shot behavior shifts on LIBERO and UR5 **[v]** | UNVERIFIED | Speculative for target selection. Coarse, low-level knobs only. |
| **Hi Robot** [2502.19417](https://arxiv.org/abs/2502.19417), **RT-H** [2403.01823](https://arxiv.org/abs/2403.01823) | Language interjections / language motions | Hierarchy: a high-level VLM emits subtask text for a low-level VLA (Hi Robot); human corrects "language motions" (RT-H) | pi0 (Hi Robot), RT-2 (RT-H) | Synthetic interjection data | Follows open-ended corrections **[m]** | No | Only works if the low level actually reads language (ours does not). |

---

## 3. True steerability: same scene, different annotation, different behavior

Few papers measure this rigorously. Most report task success in clutter or OOD, which shows *robustness*, not *controllability*.

| Paper | Protocol | Result |
|---|---|---|
| **MolmoAct** | Ambiguous two-bowl scene, users steer to the non-default bowl; staged progress (0.5 direction, 0.85 grasp, 1.0 lift) | Trace 0.75 vs language 0.42 vs pi0-FAST language 0.13 **[v]** |
| **ITPS** | User point or sketch to a specific mode in multimodal tasks; **alignment rate** against **constraint violation** | Stochastic sampling gives the best Pareto trade-off. Stronger guidance means more failures **[v]**. |
| **DynaGuide** | Steer toward a chosen articulated object (CALVIN) by goal observation; "steering success" = fraction of rollouts doing the target behavior | 70% average; 5.4x over goal-conditioning with noisy goals **[v]** |
| **MOO** | Point or detector mask on a specific object among several; success on the selected object | About 79% on unseen objects **[v]**; pointing interface demonstrated |
| **ROCKET-1** | Masks on different entities in the same frame produce different interactions | Qualitative plus aggregate +76% **[v]** |
| **VAP (Bring My Cup)** | Same-category look-alikes; **correct-object rate** reported separately from success | Better on both (numbers UNVERIFIED) |
| **RT-Trajectory / RT-Sketch** | Different sketches in the same scene | Qualitative, plus robustness under ambiguity **[m]** |
| **Point-VLA, VP-VLA, PEEK, HAMSTER** | **No controlled counterfactual test.** Clutter or OOD success only. | Gap |

**Suggested metric for us (fills this gap).** Use BEHAVIOR scenes with K at least 2 identical or similar radios, or the radio plus same-category distractors. For each scene, annotate target i in turn and run 20 or more paired rollouts per condition (our protocol):
- **Steer accuracy** = P(the policy acts on the annotated object), not just "a radio".
- **Counterfactual flip rate** = across paired (same seed, different annotation) episodes, the fraction where the acted-on object changes as the annotation changes.
- **Annotation-ablation gap** = success with the annotation minus success with a blank or mismatched annotation. This detects whether the channel is ignored, like our language.

Ground truth decides which object was touched or toggled, so scoring is automatic.

---

## (a) Synthesis

- **Strongest steerability evidence:**
  - The trained target-selection channel: mask, box or point (MOO, ROCKET-1, Point-VLA's large clutter gains on pi0.5).
  - Trace interfaces with an explicit counterfactual test (MolmoAct).
  - Diffusion/flow guidance with an alignment metric (ITPS, DynaGuide).
- **Training-free additive marks are weak on fine-tuned specialists.** Our failed outline is consistent with this: VP-VLA needed an aux grounding loss, and VAP works on generalists that still read language.
- **Training-free subtractive edits are the most reliable zero-shot fix for clutter**: BYOVLA, ARRO, PEEK masks.
- **Fit a fine-tune-on-one-task setup:**
  - Point-VLA recipe (pi0.5 plus box co-training).
  - PEEK (pi0 code, mask plus path overlays).
  - ROCKET-1 / RoboGround-style mask channel.
  - TAG (small fine-tune with p=0.1 erased swaps, then CFG at inference).
  - Aux grounding / trace targets (VP-VLA, LLARVA).
  - **All of these need training scenes where the annotation is needed** (several candidate targets), or the channel will be ignored exactly like our language.
- **Inference-time only:**
  - BYOVLA, ARRO-at-test, VAP.
  - VLS, QPILOTS, GAF (gradient guidance on frozen pi0.5).
  - V-GPS, RoboMonkey (re-ranking; diversity-limited, which is our failure mode).
  - ITPS, DynaGuide (guidance).
  - MG-Select, activation steering.
  - DSRL and Policy Decorator leave the base frozen but need RL.
- **For CyberWAM:**
  - This&That, Gen2Act and FOREWARN suggest steering the *video model*: point- or mask-conditioned generation, or scoring imagined rollouts.
  - CyberWAM's prompt brittleness argues for replacing the text slot with a visual target spec.

## (b) Most promising directions for us

1. **Annotation-conditioned co-training of pi0.5 ("one policy, wide interface")**
   - *What:* the Point-VLA and VP-VLA recipe with ground truth.
     - Render the target's GT mask or box (or a crosshair on the button) onto the head camera, **every frame**, since the R1Pro head moves. Optionally a binary mask on wrist cameras too.
     - Co-train with annotation dropout (about 50% text-only, some blank or wrong-annotation negatives).
     - Add an aux loss: predict the target box as VLM tokens (VP-VLA style).
     - **Crucially, generate demos in scenes with 2 or more radios or look-alike distractors**, where the annotated one is the one to press (relabel existing demos by adding distractor copies; or collect via the scripted or replayed press on alternative targets).
   - *Why:* it is the best-evidenced route to both clutter robustness and controllability, on our exact backbone.
   - *Risks:* needs new multi-target demos (the existing radio demos have one target, so the annotation would be ignorable); boxes drift under occlusion (GT handles this in sim but at deploy you need SAM2 tracking); LoRA on the 3090 is tight, so use Slurm.
   - *Experiment:*
     - Fine-tune (a) baseline, (b) +overlay, (c) +overlay+aux-loss on the same data.
     - Evaluate clutter success, steer accuracy, flip rate and annotation-ablation gap in 2-radio scenes, 20 or more paired rollouts per condition.

2. **Subtractive focus: GT-mask distractor removal (oracle), then a realistic version**
   - *What:*
     - (i) Inference-only oracle: hide or grey out non-target objects in the rendered image, or hide them in sim (a BYOVLA/ARRO upper bound), on the *current* policy.
     - (ii) Train-and-test ARRO/PEEK-style masking with a background-dim rather than full removal (keep obstacles at low contrast).
   - *Why:* zero-shot subtractive edits have the most robust evidence. It tells us in a day whether the clutter failure is *perceptual distraction* (fixable by focus) or *physical/kinematic* (occlusion, reachability). Masking cannot fix the second.
   - *Risks:* removing obstacles can cause collisions; the oracle overstates what a real segmenter can do.
   - *Experiment:* on the existing failure seeds, compare the current policy on raw, distractors-greyed and distractors-hidden images. If greyed recovers most failures, go for (ii) plus direction 1. If not, the problem is control, so go for direction 4.

3. **TAG-style counterfactual CFG on pi0.5's flow head**
   - *What:*
     - Fine-tune with p=0.1 swaps to a target-erased observation. In sim, render with the radio hidden: perfect counterfactuals, no inpainting.
     - At inference: v = v(erased) + w·(v(obs) − v(erased)).
     - Variant for steering: the "unconditional" input erases *the annotation* (direction 1), giving CFG on the annotation channel with a tunable strength w.
   - *Why:* published on pi0/pi0.5 with large VLABench gains (29 → 55%). It is the closest thing to a turnable "pay attention to the target" knob. It also counters an ignored conditioning channel directly, because CFG amplifies whatever the conditioning changes.
   - *Risks:* 2x inference cost; large w can push the policy off-distribution (the ITPS trade-off); no code released.
   - *Experiment:* sweep w ∈ {1, 1.5, 2, 3} on clutter seeds. Measure success and wrong-object rate. With direction 1, measure flip rate as a function of w.

4. **Gradient-guided or noise-space steering instead of best-of-N (VLS / QPILOTS / DSRL)**
   - *What:* replace re-ranking with:
     - (i) cost-gradient guidance on the pi0.5 flow integration, with cost = distance from the predicted EE path (via FK or the chunk's EE targets) to the GT button pose, plus a collision term (ITPS / VLS style);
     - or (ii) DSRL: a small SAC policy over the initial noise, with a sparse sim reward (radio toggled).
   - *Why:* our best-of-N failed for lack of diversity. Guidance and noise-RL *create* diverse, on-manifold candidates. DSRL is shown on pi0 and is sample-efficient. Sim reward is free.
   - *Risks:* the guidance-strength vs distribution-shift trade-off; mapping actions to EE space for R1Pro (joint-space chunks need FK); DSRL needs thousands of episodes (Slurm, detached).
   - *Experiment:* on the failure seeds, compare best-of-N (baseline), guided sampling at 3 strengths, and DSRL after N episodes. Metrics: success and constraint violations.

5. **(CyberWAM) Visual target spec for the world-action model**
   - *What:* swap CyberWAM's brittle text prompt for a target mask or point channel on the first frame (This&That / Gen2Act style), or FOREWARN-style selection by scoring imagined videos with a GT-segmentation check ("did the target radio's button region change?").
   - *Why:* its prompt brittleness makes language a dead end, and video models are natural to condition on spatial inputs.
   - *Risks:* fine-tuning Wan2.2 is expensive; the action expert may not follow imagined video faithfully.
   - *Experiment:* first the cheap version. Sample several videos, select by GT check, execute, and measure the gain over a single sample.

## (c) Open questions

- Does an annotation channel survive single-task fine-tuning without multi-target data? The literature suggests no; nobody has tested this directly on pi0.5. We can, cheaply, with the ablation gap.
- **Which form works best for a mobile bimanual robot with a moving head camera?** Candidates: first-frame box (Point-VLA), per-frame overlay, separate mask channel (MOO, ROCKET-1), or patch-attention restriction (RoboGround). VP-VLA found the overlay on the main RGB worse than a dedicated view.
- How well do policies trained on GT masks transfer to SAM2/VLM-produced masks (noise, drift, occlusion)? Train with corrupted masks?
- Are our clutter failures perceptual (focus fixes them) or physical (occlusion, reachability)? Direction 2 answers this first.
- Is CFG or guidance strength a reliable steering knob, or does it trade alignment for failures as in ITPS?
- Can one policy combine target selection (mask) with "how" hints (trace / key point) without either being ignored? Co-training ratios are unreported or inconsistent (Point-VLA 1:1 vs 1:0.42).
- No public code for Point-VLA, VP-VLA or TAG. PEEK (pi0 integration), ROCKET-1, DynaGuide and DSRL have code and are the fastest to build on.
