# Survey B: fine-tuning a VLA without losing steerability (and building steerability in)

Written 2026-12-04 for the steering project (pi0.5 / openpi, R1Pro radio task in BEHAVIOR). This survey goes deeper
on Part B4 of `steering/LITERATURE.md`. Entries already listed there are cross-referenced as "(LIT #n)" and not
repeated in full. Each entry gives the idea, what is preserved or added, method, base model, data/compute, evidence,
code, and relevance to us.

**Verification legend.** Numbers marked *(verified)* were read from the arXiv abstract or HTML in this session. Entries
marked **UNVERIFIED** come from my memory of the paper or from a secondary summary, and were not re-read this
session. Check those before citing them.

**Our problem in one line.** After fine-tuning pi0.5 on ~200 radio demos, the prompt moves predicted hand positions
by 0.16-0.19 cm. Re-sampling the noise moves them 0.7-1.8 cm (NOTES.md 2026-12-01). The released checkpoint was
already trained 50k steps on one fixed prompt. In 124/200 human demos the right hand lifts and the left hand
presses, and the policies reproduce that regardless of the prompt.

---

## 1. Preserving capabilities and instruction following during VLA fine-tuning

### 1.1 Diagnoses: "instruction blindness" is the norm after fine-tuning

**LIBERO-PRO** (LIT #19) and **LIBERO-Plus** (LIT #18), 2025
- Idea: success above 90% on LIBERO hides memorisation. Policies keep executing the same task when the instruction
  is corrupted, blanked or replaced.
- Evidence: LIBERO-Plus reports that models "tend to ignore language instructions completely". Its camera and
  initial-state perturbations drop success from 95% to below 30%.
- Caveat (arXiv 2610.19438, below): blanking the prompt cannot separate "ignores language" from "falls back on a
  prior". The cleaner probe swaps in a different task's instruction.
- Code: https://sylvestf.github.io/LIBERO-plus/ ; LIBERO-PRO: https://arxiv.org/abs/2510.03827
- Relevance: our offline probe (same obs, same noise, different prompt) is the per-state version of these tests.
  It matches their conclusion. Our "garbage prompt still turns the radio on, 7/10" is LIBERO-PRO's corrupted-
  instruction test.

**LangGap**: Hou & Zhao, [arXiv 2603.00592](https://arxiv.org/abs/2603.00592) (2026)
- Idea: the root cause is benchmark design. In LIBERO each scene layout maps to exactly one task, so language is
  redundant. LangGap keeps the scene fixed and varies only the instruction, along four dimensions: object, target,
  spatial description and drawer action. That gives 99 tasks.
- Base model: pi0.5, fine-tuned with LoRA (lr 1e-4, batch 8) *(verified)*.
- Evidence *(verified)*:
  - pi0.5 scores 93.8% on original instructions and 21.4% on the extended tasks. Change-Target scores 0%.
  - Single-task training on 56 same-scene counterfactual demos (20k steps) raises one task from 3.75% to 90%.
  - Multi-task training reaches 28% on five extended spatial tasks. Adding the 40 official LIBERO tasks drops this
    to 4%: same-scene data gets diluted in joint training.
  - Multi-task training on extended tasks only falls from 26.2% to 6.2% as it scales to 16 tasks. Data alone has
    limited effect.
- Data/compute: about 150 scripted demos per counterfactual task (robosuite OSC waypoint scripts), 4,093 demos in
  the largest run, 200k steps, one RTX 4090.
- Code: https://github.com/YC11Hou/langgap (the paper says "will be available"; may not be populated).
- Relevance: **this is the closest analogue to our setup**, with the same model, scripted counterfactual demos and a
  single consumer GPU. Two lessons: 13 counterfactual scenes is roughly 10x too few, and counterfactuals get diluted
  when mixed with a large default dataset. Our oversampling x30 copies 13 scenes and adds no new scene diversity.

**LIBERO-CF / Counterfactual Action Guidance (CAG)**: Fang et al., [arXiv 2602.17659](https://arxiv.org/abs/2602.17659) (2026) (LIT #9)
- Idea: a counterfactual benchmark (same layout, alternative feasible instruction) plus inference-time guidance.
  CAG runs the policy alongside a language-unconditioned branch and amplifies the difference between them.
- Method:
  - TF-CAG is training-free: it uses the same VLA with a null prompt as the unconditioned branch.
  - VA-CAG instead trains a separate vision-action model.
- Base model: pi0.5.
- Evidence *(verified)*:
  - TF-CAG: +9.7 language grounding and +3.6 success.
  - VA-CAG: +15.5 grounding and +8.5 success.
  - Real world: +9.4 grounding and +17.2 success.
  - LIT reports base pi0.5 at 30.8% grounding.
- Code: project page https://vla-cf.github.io/ (repo not confirmed).
- Relevance: **this can be tried today on our checkpoints with no training.** It is CFG for a flow policy:
  v = v(prompt) + w·(v(prompt) − v(null)). In our case it will only help if the prompt carries *some* signal. The
  0.17 cm prompt effect against the 1.7 cm noise effect suggests the signal is tiny, but amplification by w=3-5 is
  cheap to test.

**Residual Semantic Steering (RSS)**: [arXiv 2601.04052](https://arxiv.org/abs/2601.04052) (2026)
- Idea: subtract the null-text "visual instinct" from the conditioned score and scale the residual by γ (RAS). At
  training time, average the loss over LLM paraphrases of each instruction (MCSI).
- Base models: pi0 and pi0.5. 30k steps, batch 32 *(verified)*.
- Evidence *(verified)*:
  - Instruction-overwriting perturbations: pi0 rises from 52.4% to 82.2%, pi0.5 from 75.9% to 87.0%.
  - Obfuscated instructions on pi0.5: 75.6% to 78.7%.
  - OOD transfer: paraphrase training alone (55.7%) beats RAS + MCSI (53.0%).
  - γ = 1.25-1.5.
- Code: none found.
- Relevance: another CFG-style data point on pi0.5. The guidance scales are small (γ ≤ 1.5), so guidance refines a
  signal the model already has and does not create one.

**Paraphrase Consensus Is Not Self-Consistency**: Li et al., [arXiv 2610.19438](https://arxiv.org/abs/2610.19438) (2026)
- Idea: a "language share" metric, (success with the correct instruction − success with another task's
  instruction) / success with the correct instruction. The wrong instruction stays fluent and in-distribution.
- Evidence *(verified)*:
  - OpenVLA-OFT needs the instruction for 100% of its LIBERO-Goal success but only 2% of its LIBERO-Object success.
  - Test-time paraphrase voting does not fix rewording loss.
  - LoRA training on paraphrases does fix it: −32.0 becomes +2.0 points.
  - Base models: OpenVLA, OpenVLA-OFT, pi0.5.
- Code: the paper says it is released (URL not seen).
- Relevance: we should report the language-share metric (correct vs. swapped instruction, paired by seed) next to
  our offline sensitivity ratio. It turns "instruction-blind" into a number comparable with the literature.

**Do VLAs Really Follow Instructions? How-level instruction following**: Park et al., [arXiv 2610.21251](https://arxiv.org/abs/2610.21251) (2026)
- Idea: separates *what*-level instructions (which task) from *how*-level ones (how to do it). How-level instructions
  do not help current VLAs and *lower* success. SIMPLER-IN is a benchmark where success needs instruction-only
  conditions.
- Fix *(verified, qualitative)*: segment-level enriched instructions make actions *respond* to how-level text.
  Success does not rise consistently, and the effect does not reach out-of-distribution how-level instructions.
- Code: none listed.
- Relevance: **"use your left hand" and "without picking it up" are exactly how-level instructions.** The
  literature now says these are an open problem even with targeted data. This supports the mentors' view that
  language is not the best steering channel for *how* to act.

**Flatness Preserves Instruction Following in VLAs (SAM)**: Zhang & Bisk, [arXiv 2606.23641](https://arxiv.org/abs/2606.23641) (2026) (LIT #33)
- Idea: low-data fine-tuning lands in sharp minima, which wipes out language grounding ("instruction blindness").
  Sharpness-aware minimisation on the *same data* preserves it.
- Method:
  - SAM is applied globally on top of AdamW.
  - A lower LR alone already helps.
  - SAM + SWA stacks further.
  - The action head is the sharpest component, but global SAM beats per-component SAM.
- Base model: pi0.5 (with KI and EMA), checked on OpenVLA-OFT. 30k steps on 40 LIBERO tasks.
- Evidence *(verified; abstract and intro report relative gains that do not match absolute ones, so check the
  tables)*:
  - Table II averages, LR+SAM vs. LR alone: LIBERO-PRO 42.2 vs. 35.6, LangGap 35.5 vs. 33.2, LIBERO-CF 51.4 vs. 48.5.
  - Real world: 13.8% to 36.3%.
  - Sharpness falls from 0.022 to 0.010.
  - Training-task retention (average change): SAM −1.1, LoRA −8.1, CFG −7.6, CAG −5.8. **LoRA forgot the most.**
- Compute: about 2x per step, plus extra memory. ρ is tuned, but its value is not given in the parts I read.
- Code: none found.
- Relevance: SAM is a cheap optimizer swap in openpi (JAX/optax: wrap the gradient). The 2x cost is acceptable on
  the cluster. The caveat is that SAM *preserves* grounding the base model had; it does not create grounding for a
  label that is redundant in the data. Our base checkpoint already ignored the prompt (0.18 cm at release), so the
  expected gain is small unless combined with counterfactual data.

### 1.2 Architectural / training-recipe preservation

**Knowledge Insulation (pi0.5 + KI)**: Driess et al. (Physical Intelligence), [arXiv 2505.23705](https://arxiv.org/abs/2505.23705), NeurIPS 2025 (LIT #29)
- Idea: gradients from a freshly initialised action expert damage the VLM. The fix is to stop gradients from the
  expert into the backbone, train the backbone on discrete FAST action tokens, and co-train on VLM data.
- Evidence (secondary summaries, UNVERIFIED details):
  - Language following of about 85% vs. 69% for joint training without stop-gradient.
  - About 7.5x fewer steps than pi0.
  - A frozen backbone performs very poorly.
  - A critique notes that co-training alone recovers much of the language following, so two mechanisms are
    confounded.
- Code: KI checkpoints are not in openpi as far as I know (UNVERIFIED). openpi ships pi0.5 base and fine-tune
  configs: https://github.com/Physical-Intelligence/openpi
- Relevance: our attempt (1) froze the VLM and trained only the expert. That *is* insulation, but the frozen prefix
  features hardly differ between "left" and "right", so the expert has nothing to read. KI's recipe keeps the
  backbone *trainable* through the FAST-token loss while insulating it from the expert. The openpi analogue is to
  add a FAST-token or text loss on the backbone (for example, predict the hand label or the subtask as text) while
  stopping the expert's gradients.

**pi0.5**: Physical Intelligence, [arXiv 2504.16054](https://arxiv.org/abs/2504.16054) (LIT #28)
- Idea: co-train on multi-robot data, web VQA, subtask prediction and object detection. At inference the model first
  predicts a high-level subtask in text, then actions conditioned on it.
- Ablations: removing web data hurts out-of-distribution object/language following (UNVERIFIED magnitudes).
- Relevance: pi0.5's own language following depends on co-training with *text-generation targets*. Our fine-tunes
  dropped all of these. A small "auxiliary text target" (predict the subtask or the hand label as text from the
  image) is the cheapest way to restore the pathway.

**VLM2VLA / Actions as Language**: Hancock et al. (Princeton), [arXiv 2509.22195](https://arxiv.org/abs/2509.22195), ICLR 2026 (LIT #30)
- Idea: forgetting comes from distribution mismatch, so write actions as natural-language strings. Then LoRA alone,
  without co-training, keeps VQA and instruction following.
- Data: Bridge v2, relabelled by Gemini 2.5 into subtasks and motions.
- Evidence (secondary summary, UNVERIFIED):
  - Retains more than 85% of base VQA, while OpenVLA and ECoT collapse to near 0.
  - Out-of-distribution: 60% vs. 30% for an action-token ablation.
  - Multilingual instructions: 53% vs. OpenVLA's 1%.
  - About 6 s per action cycle.
  - LoRA is "necessary but not sufficient".
- Code: https://vlm2vla.github.io/
- Relevance: too slow and too coarse for bimanual pressing. The useful idea is that "keep training targets
  in-distribution for the VLM" applies to our auxiliary-text-loss idea.

**Enhancing Generalization by Preserving Pretrained Representations**: Grover et al., [arXiv 2509.11417](https://arxiv.org/abs/2509.11417) (2025)
- Method: a dual vision encoder (one frozen, one trainable), a string-based action tokenizer, and co-training with
  spatial-reasoning and affordance VL data.
- Evidence: gains on paraphrased instructions and visual perturbations (no numbers on the abstract page).
- Code: project page https://gen-vla.github.io/
- Relevance: the frozen-plus-trainable encoder trick is cheap insurance against visual forgetting in openpi.

**InstructVLA** (LIT #31) and **ChatVLA** (LIT #32)
- Idea: MoE or phased training to keep multimodal skills.
- InstructVLA finds that naive co-training "does not yield significant benefits" unless the VL data is *embodied*
  reasoning annotation.
- Relevance: generic web VQA co-training is unlikely to fix a hand-choice label. *Task-relevant* text targets are
  what count.

**OpenVLA-OFT**: Kim, Finn & Liang, [arXiv 2502.19645](https://arxiv.org/abs/2502.19645) (LIT #39)
- Relevance: the OFT+ ALOHA variant added **FiLM** language conditioning to the vision backbone *because* the policy
  ignored language. Language entered only as tokens the action head could skip. This is an architectural route:
  make the condition modulate visual features directly, so it cannot be bypassed. Code:
  https://github.com/moojink/openvla-oft

**LoRA Learns Less and Forgets Less**: Biderman et al., [arXiv 2405.09673](https://arxiv.org/abs/2405.09673) (2024, LLMs, UNVERIFIED details)
- Idea: LoRA underperforms full fine-tuning on the target domain but forgets less of the source domain.
- Contrast: the SAM paper finds LoRA has the *worst* training-task retention in VLAs (−8.1). The VLA evidence is
  mixed.
- Relevance: do not assume LoRA preserves language. Our LoRA-on-the-LLM attempt agrees.

### 1.3 Weight-space merging / interpolation (WiSE-FT for robots)

**WiSE-FT**: Wortsman et al., [arXiv 2109.01903](https://arxiv.org/abs/2109.01903) (CVPR 2022)
- Idea: linearly interpolate zero-shot and fine-tuned weights. This keeps in-distribution gains and recovers
  out-of-distribution robustness.
- Relevance: the template for RETAIN.

**RETAIN**: Yadav et al., [arXiv 2512.08333](https://arxiv.org/abs/2512.08333), ICLR 2026
- Idea: θ = (1−α)·θ_pre + α·θ_ft, optionally with separate α for vision, language and action expert. It counters
  overfitting and forgetting when fine-tuning a generalist on 50-100 demos.
- Base models: pi0 (LIBERO, flow expert) and pi0-FAST-DROID (real) *(verified)*.
- Evidence *(verified)*:
  - Out-of-distribution target-task success above 60% (plates) and near 80% (whiteboard), vs. 30-50% for baselines.
  - Generalist retention matches the pretrained model (44 DROID tasks and 20 LIBERO tasks).
  - Merging only the language model (α_l = 0.8, α_v = α_a = 1) does about as well as merging everything.
  - Sequential skill addition beats co-fine-tuning.
  - α is chosen from {0.25, 0.5, 0.75} on one out-of-distribution scene.
- Code: project page https://retain.yajatyadav.com/ (repo not confirmed).
- Relevance: **free to test**, since it needs only two checkpoints (pi05_base and our fine-tune) and an α sweep.
  Merging only the LLM is attractive: it could restore the base model's prompt-sensitive prefix features while
  keeping our fine-tuned expert. The risk is that our fine-tuning started from the BEHAVIOR-challenge checkpoint,
  not pi05_base, so it is unclear which pretrained reference has the language skill (see open questions).

**Bring Back Language to Actions**: Aissi et al., [arXiv 2611.18891](https://arxiv.org/abs/2611.18891) (2026) (LIT #36)
- Idea: run SVD on the VLA − VLM task vector and learn per-component mixing coefficients to restore VLM grounding.
- Evidence: tested on LIBERO only. It assumes the VLM and VLA share a backbone.
- Relevance: a finer-grained RETAIN. Try it only if plain interpolation shows a trade-off curve worth refining.

**Trajectory-Calibrated Merging of Embodied Policies**: [arXiv 2611.25575](https://arxiv.org/abs/2611.25575) (2026)
- Idea: merge several pi0.5 specialists into one policy.
- Evidence (from the search snippet, UNVERIFIED): 77.8% on LIBERO vs. 44.8% for plain weight averaging.
- Relevance: the route to "one wide-interface policy" from per-task specialists. Tune each task separately, then
  merge.

### 1.4 Continual / lifelong robot learning (hard tasks without forgetting simple ones)

**LIBERO** (lifelong benchmark): Liu et al., [arXiv 2306.03310](https://arxiv.org/abs/2306.03310) (NeurIPS 2023 D&B)
- Content: 130 tasks with suites for spatial, object, goal and entangled knowledge transfer, plus sequential
  ER / EWC / PackNet baselines.
- Finding (UNVERIFIED wording): sequential fine-tuning forgets badly, and ER / PackNet help.
- Code: https://github.com/Lifelong-Robot-Learning/LIBERO

**TAIL**: Liu et al., [arXiv 2310.05905](https://arxiv.org/abs/2310.05905) (ICLR 2024)
- Idea: task-specific adapters (LoRA, prefix, bottleneck) for continual imitation; LoRA is best.
- Evidence (UNVERIFIED): no forgetting by construction, using about 1% of parameters per task.
- Relevance: per-task adapters plus a router is the simplest "never forget" baseline.

**LOTUS**: Wan et al., [arXiv 2311.02058](https://arxiv.org/abs/2311.02058) (ICRA 2024)
- Idea: open-vocabulary skill discovery with DINOv2 features, building a growing skill library with a meta-
  controller.
- Evidence (UNVERIFIED): about 11% better success than baselines on LIBERO.

**M2Distill**: Roy et al., [arXiv 2410.00064](https://arxiv.org/abs/2410.00064) (2024)
- Idea: multi-modal distillation (vision, language, action distributions) from the previous-task policy while
  learning new tasks.
- Evidence (UNVERIFIED): state of the art on the LIBERO lifelong suites.
- Relevance: distilling the base policy's prompt-conditioned outputs is a regulariser that targets *steerability*
  directly. See experiment idea E5.

**Sparse Diffusion Policy**: Wang et al., [arXiv 2407.01531](https://arxiv.org/abs/2407.01531) (CoRL 2024, UNVERIFIED details)
- Idea: MoE experts inside a diffusion policy, adding experts for new tasks and freezing old ones.

**CORAL**: Luo et al., [arXiv 2603.09298](https://arxiv.org/abs/2603.09298) (2026)
- Idea: one LoRA expert per task on a frozen VLA. A manager routes language instructions to an expert and swaps
  experts at runtime.
- Platform: tested on a **Galaxea R1 dual-arm mobile manipulator**, plus LIBERO, WidowX and Google Robot.
- Evidence: the abstract says it "substantially outperforms joint training" (no numbers seen).
- Code: project page https://frontierrobo.github.io/CORAL
- Relevance: the robot is close to the R1Pro. Note that routing on language means steerability is moved to a
  discrete switch: a wide interface by *modularity*, not by one network.

**Simple Recipe Works: VLAs are Natural Continual Learners with RL**: Hu, ..., Stone, Martín-Martín, [arXiv 2603.11653](https://arxiv.org/abs/2603.11653) (2026)
- Finding *(verified, qualitative)*: sequential LoRA fine-tuning with **on-policy RL** shows little or no forgetting
  and keeps zero-shot generalisation. Removing pretraining, LoRA or on-policy RL brings forgetting back.
- Code: https://github.com/UT-Austin-RobIn/continual-vla-rl
- Relevance: much of the forgetting may come from *SFT on narrow data*, not from fine-tuning as such. RL fine-tuning
  (see also LIT #37) is a longer-term option on the cluster.

**Real-world continual VLA learning**: [arXiv 2605.26820](https://arxiv.org/abs/2605.26820) (LIT #38) and **Near-Zero Forgetting Is Not Enough**: [arXiv 2611.31511](https://arxiv.org/abs/2611.31511) (2026)
- Findings:
  - Naive sequential SFT forgets badly on real robots.
  - A *small replay buffer* largely fixes it.
  - Action normalisation details matter.
  - Out-of-distribution performance on old tasks can collapse even when in-distribution forgetting is near zero.
- Relevance: when we add a harder variant, keep 10-30% replay of the simple variant *and* evaluate old tasks under
  perturbation, not only in-distribution.

---

## 2. Making policies steerable by construction

### 2.1 Counterfactual / hindsight relabelling

**DIAL**: Xiao et al., "Robotic Skill Acquisition via Instruction Augmentation with VLMs", [arXiv 2211.11736](https://arxiv.org/abs/2211.11736) (RSS 2023)
- Idea: fine-tune CLIP on a small labelled set, then relabel a large unlabelled dataset with many alternative valid
  instructions (hindsight).
- Evidence (UNVERIFIED): about 60% better on novel instructions.
- Relevance: hindsight relabelling adds *valid* descriptions of what happened. It does not create counterfactual
  contrast, which is what we lack.

**CAST**: Glossop, Chen, Bhorkar, Shah & Levine, [arXiv 2508.13446](https://arxiv.org/abs/2508.13446) (2025, v2 June 2026)
- Idea: create counterfactual *trajectories*, not just labels. At decision points, a VLM proposes an alternative
  instruction and an atomic policy generates the action chunk that branches off to follow it. The policy then sees
  the same observation with different instructions mapped to different actions.
- Base model: PaliGemma 3B plus action tokens *(verified)*.
- Data *(verified)*:
  - Navigation: 16k trajectories, 65k labels, 86k counterfactual chunks.
  - Manipulation: 60k Bridge trajectories, 500k counterfactual instruction-action pairs.
- Evidence *(verified)*:
  - Navigation: about 27% better than a standard VLA.
  - Manipulation with distractors: 35/60 vs. 19/60.
  - Human-judged label accuracy: about 70% for counterfactuals.
  - No ablation on the amount of counterfactual data.
- Code: https://github.com/catglossop/CAST ; checkpoints at HF catglossop/CounterfactualVLA.
- Relevance: **this is the method our attempt (3) approximated, at roughly 1/1000 of the scale.** Their contrast
  pairs come from *many different scenes*. Ours came from 13 scenes repeated 30x. In BEHAVIOR we can do better than
  CAST, since our scripted generator can *execute* the counterfactual in sim (both hands from the identical saved
  state), so the labels are exactly right.

**Steerable Policies**: Chen, Bhatia, Glossop, ..., Driess, Pertsch, Levine, [arXiv 2602.13193](https://arxiv.org/abs/2602.13193) (2026) (LIT #15)
- Idea: train a VLA on synthetic commands at many abstraction levels (subtask, motion, grounded pixel coordinates).
  Drive it with a learned reasoner or with an off-the-shelf VLM prompted in-context.
- Evidence: beats embodied-reasoning VLAs and hierarchical baselines in the real world (abstract; no numbers seen).
- Code: project page https://steerable-policies.github.io (UNVERIFIED whether code is released).
- Relevance: **the same group (with PI authors) chose pixel coordinates as one steering level.** Grounded points are
  a supported interface for pi0.5-family models.

**STEER**: Smith et al. (Google DeepMind), [arXiv 2411.03409](https://arxiv.org/abs/2411.03409) (LIT #14)
- Idea: a proprioception-based automatic labeller tags object-centric skills (grasp angle, approach direction,
  re-orientation). A VLM or human composes them.
- Evidence: about 15 in-the-loop instructions for a baseline vs. 5 open-loop commands with STEER. Pouring zero-shot
  reaches 60% (secondary).
- Relevance: **the labelling trick fits our problem.** Labels like "grasp with the left hand" or "press without
  lifting" can be *computed from proprioception and contact* in sim. That is how STEER gets dense labels for free.
  The difference from our attempt is that STEER labels are dense and diverse over a large multi-task dataset, so
  each label is not predictable from the scene.

**RT-H** (LIT #11), **YAY Robot** (LIT #12), **Hi Robot** (LIT #13)
- Idea: language motions or atomic commands as an intermediate layer. Hi Robot generates *synthetic interjection
  data* ("no pickles") for a pi0 low-level policy.
- Relevance: these make steering work by giving the low level a vocabulary of short-horizon commands that are
  **each grounded by many examples across many tasks**. A one-task, one-scene dataset cannot provide that.

**OK-Robot**: Liu et al., [arXiv 2401.12202](https://arxiv.org/abs/2401.12202) (2024)
- Idea: a modular open-vocabulary pipeline (detector, grasp model, navigation) with no end-to-end policy.
- Evidence (UNVERIFIED): 58.5% pick-and-drop success in 10 real homes.
- Relevance: the "steerability by modularity" extreme and the baseline the mentors' "too easy" critique points at.

### 2.2 Data augmentation and generation that forces conditioning

**MimicGen**: Mandlekar et al., [arXiv 2310.17596](https://arxiv.org/abs/2310.17596) (CoRL 2023); **SkillMimicGen**: Garrett et al., [arXiv 2410.18907](https://arxiv.org/abs/2410.18907); **DexMimicGen**: Jiang et al., [arXiv 2410.24185](https://arxiv.org/abs/2410.24185) (bimanual)
- Idea: segment a few human demos into object-centric subtasks, transform them to new object poses, and replay them
  in sim to generate thousands of demos. The DexMimicGen variant is bimanual.
- Evidence (UNVERIFIED): MimicGen turns about 200 source demos into 50k.
- Code: https://github.com/NVlabs/mimicgen
- Relevance: **"densely sample many environments within one task" is what MimicGen does.** Our 200 human radio demos
  plus BEHAVIOR's ground-truth radio pose are exactly its inputs. Mirroring a demo onto the other hand (left/right
  swap of a bimanual segment) would give hand counterfactuals at scale.

**GenAug**: Chen et al., [arXiv 2302.06671](https://arxiv.org/abs/2302.06671) (RSS 2023); **ROSIE**: Yu et al., [arXiv 2302.11550](https://arxiv.org/abs/2302.11550) (RSS 2023); **CACTI**: Mandi et al., [arXiv 2212.05711](https://arxiv.org/abs/2212.05711) (2022)
- Idea: diffusion inpainting to change objects, backgrounds and distractors in existing demos while keeping the
  actions.
- Relevance: visual robustness, not conditioning. In BEHAVIOR we have ground-truth masks, so we can paste
  distractors (second radios) and create *ambiguity* directly (PLAN T2).

**RoboEngine**: Yuan et al., [arXiv 2503.18738](https://arxiv.org/abs/2503.18738) (2025)
- Idea: Robo-SAM segmentation plus physics-aware background generation; plug-and-play augmentation.
- Evidence *(verified)*: one-scene training generalises to 6 unseen scenes, more than 200% over no augmentation.
- Code: https://github.com/michaelyuancb/roboengine (pip-installable).
- Relevance: we do not need its segmentation (we have ground truth), but its "texture" mode is a ready-made
  augmentation for the clutter/background axis.

### 2.3 Guidance on the condition (CFG), prompt dropout, contrastive conditioning

- **CFG background**: Ho & Salimans, [arXiv 2207.12598](https://arxiv.org/abs/2207.12598).
  - Training: drop the condition about 10% of the time.
  - Sampling: ε = ε_u + w(ε_c − ε_u).
  - Robot precedents: Decision Diffuser (Ajay et al., [arXiv 2211.15657](https://arxiv.org/abs/2211.15657)) uses CFG
    over returns, skills and constraints. CAG and RSS (above) apply it to pi0.5.
- **Action Coherence Guidance**: [arXiv 2510.22201](https://arxiv.org/abs/2510.22201).
  - Guidance for flow VLAs (GR00T-N1, pi0, SmolVLA) that targets smoothness, not the condition.
  - Evidence *(verified)*: +6.7 on RoboCasa.
  - Includes a CFG baseline.
- **BayesVLA** (LIT #35).
  - Factorises the policy into a visual-action prior p(a|o) and a language likelihood p(l|o,a). This is a principled
    way to stop vision from swamping language.
- Why this matters for us:
  - The "prompt effect ≪ noise effect" observation means the learned conditional p(a | o, ℓ) is nearly equal to
    p(a | o).
  - Hand choice is a **mode** of a bimodal action distribution, so in a flow model the *noise* picks the mode.
  - CFG is the standard tool for making a weak condition select the mode. It needs an unconditional branch
    (prompt dropout during fine-tuning, or the null prompt as a training-free approximation, as in TF-CAG).
  - CFG cannot invent a signal the network never learned. If ∂v/∂ℓ ≈ 0, amplifying it amplifies noise. The CAG
    paper's VA-CAG beats TF-CAG for exactly this reason: a properly trained unconditional model helps.

---

## 3. Wide-interface policies: which interfaces stay controllable after task fine-tuning?

| Interface | Representative work | Evidence it steers / survives fine-tuning | Notes for us |
|---|---|---|---|
| Free-form language | pi0.5, RT-2, LangGap, LIBERO-CF, How-level paper | **Weak after narrow FT.** What-level instructions degrade (LangGap: 93.8% to 21.4%). How-level instructions barely work even with targeted data (2610.21251). | Matches our 3 failures and the mentors' experience |
| Language motions / atomic commands | RT-H, STEER, Hi Robot, Steerable Policies | Works when each command is grounded across many tasks and scenes | Needs a multi-task dense-label dataset; feasible in sim with proprioceptive labelling |
| Pixel points / coordinates | Steerable Policies, RoboPoint (LIT #41), MOKA (LIT #42) | A supported steering level in Steerable Policies; RoboPoint supplies points | Points are cheap to give from ground-truth poses at train time |
| 2-D traces drawn on the image | RT-Trajectory ([arXiv 2311.01977](https://arxiv.org/abs/2311.01977)), TraceVLA (LIT #40), HAMSTER ([arXiv 2502.05485](https://arxiv.org/abs/2502.05485)), MolmoAct (LIT #45), GT-VLA ([arXiv 2609.31904](https://arxiv.org/abs/2609.31904)) | TraceVLA: drawing on the image beats describing points in text. HAMSTER: a trace-conditioned low level transfers sim to real. RT-Trajectory: hand-drawn sketches generalise to new motions (UNVERIFIED numbers). MolmoAct: users edit traces to steer. | **Best fit for "which hand / which path".** A trace drawn from the commanded gripper is unambiguous, and the condition is not predictable from the scene if both hands are used for the same scene |
| Masks / boxes / paths overlay | PEEK ([arXiv 2509.18282](https://arxiv.org/abs/2509.18282)), ARRO (LIT #44), BYOVLA ([arXiv 2410.01971](https://arxiv.org/abs/2410.01971), UNVERIFIED details) | PEEK *(verified)*: VLM-predicted paths and masks overlaid in closed loop during training and inference; 2-3.5x gains for VLAs; code and pi0 checkpoints at https://github.com/peek-robot/peek | Directly reusable recipe: overlay ground-truth paths and masks at train time, VLM- or user-provided at test time |
| Goal images / sketches | RT-Sketch ([arXiv 2403.02709](https://arxiv.org/abs/2403.02709)), GHIL-Glue, SuSIE (UNVERIFIED) | Goal-conditioned policies follow goals better than language when the goal is visual | Heavy for "turn on radio"; useful for placement tasks |
| Discrete skill / expert switch | CORAL, TAIL | Never forgets, by construction | Interface is a menu, not continuous steering |
| Inference-time guidance (no training) | ITPS, DynaGuide ([arXiv 2506.13922](https://arxiv.org/abs/2506.13922)), V-GPS, FOREWARN (LIT #1-5) | DynaGuide *(verified)*: 70% average steering; steers to a behaviour seen in 1% of training data at 40% | Works only if the behaviour is *in* the policy's support. Our NOTES show the left-hand press is in support (58/200 lift L / press L), so guidance toward it is feasible |

**Summary of section 3.**
- No paper shows *language* steerability surviving narrow single-task SFT without counterfactual data or guidance.
- Visual interfaces (traces, points, masks) have the strongest evidence of controllability. The reason is that the
  annotation is *spatially aligned* with the action: the drawn path nearly *is* the action, so the model finds it
  easier to use than to ignore.
- Visual annotations are *also* ignored if they are redundant. Our PLAN notes untrained outlines on Comet did
  nothing. Ambiguity by construction is still required.

---

## 4. Synthesis

### (a) Why our relabelling attempts likely failed, and what the literature says would work

1. **The condition was redundant with the image (shortcut learning).**
   - This is the central finding of LangGap, LIBERO-CF, LIBERO-PRO/Plus and the paraphrase paper. When scene →
     behaviour is a function, gradient descent never needs ℓ.
   - In our human demos, hand choice correlates with radio pose, and 124/200 demos share one pattern.
   - The "without picking it up" label is predictable from the start state too.
2. **Counterfactual contrast was too small and not diverse.**
   - CAST uses about 500k counterfactual pairs over 60k scenes. LangGap needs about 56-150 same-scene demos *per
     counterfactual task* to reach 90% single-task, and its gains dilute under mixing.
   - Our 13 scenes x30 oversampling adds 13 *distinct* contrasts. The network can memorise them (13 initial states
     → label) without learning a general "left vs. right" mapping.
3. **The pathway for the words was blocked or weak.**
   - Attempt 1 froze the VLM. The prefix embeddings for "left" vs. "right" differ by one token inside a long prompt,
     and the expert attends to about 800 image tokens.
   - KI shows a *frozen* backbone is bad, and that a trainable but insulated backbone with a *text/FAST loss* is what
     keeps language.
   - Attempt 2 (LoRA on the LLM) unblocked the pathway but kept the redundancy problem. SAM paper data also says LoRA
     retains least.
4. **The starting checkpoint was already instruction-blind.**
   - 50k steps on one fixed prompt, with prompt sensitivity of 0.18 cm at release. Preservation methods (SAM, RETAIN,
     KI) preserve what exists. We first need to *create* the dependence.
   - RETAIN toward `pi05_base` (which still follows language) is the one preservation method that could reintroduce
     it.
5. **How-level instructions are a known open problem** (2610.21251). Even with enriched segment-level labels, the
   actions respond but success does not improve.
6. **Mode selection by noise.**
   - The hand choice is a mode, and flow sampling selects modes by noise. A weak condition loses to noise unless it
     is amplified (CFG/CAG) or made strong by data.
   - Our sensitivity ratio (prompt / noise ≈ 0.1) is exactly the regime where CFG with an unconditional branch is
     the standard remedy.

**What the literature says works, ranked by evidence:**
1. Counterfactual data at scale, *same scene with different conditions mapped to different actions*, spread over
   **many** scenes: CAST, LangGap, Steerable Policies, STEER.
2. Keep the VLM trainable but insulated, plus task-relevant text targets (KI, pi0.5 co-training). Avoid frozen
   features.
3. Conditioning that cannot be skipped: visual overlays aligned with the action (TraceVLA, PEEK, MolmoAct, HAMSTER),
   or FiLM (OFT+).
4. Prompt dropout plus CFG/CAG at inference to sharpen a weak but real condition.
5. Preservation on top: SAM / lower LR / SWA (flatness), RETAIN merging (especially LLM-only), and replay of simple
   tasks (10-30%).

### (b) Experiment proposals (ranked by expected value)

Common protocol for all experiments:
- Paired evaluation: the same saved initial states and seeds across conditions, ≥20 rollouts per condition (≥20
  scenes x each command where steering is tested).
- Tests: McNemar for paired binary outcomes; Wilcoxon on the per-state offline sensitivity ratio.
- Metrics:
  - **Compliance**: does the commanded hand press or grasp? Measured from contact and trace, as NOTES does now.
  - **Task success**.
  - **Language share / annotation share**: success with the correct condition minus success with the swapped one,
    divided by success with the correct one.
  - **Offline sensitivity ratio**: prompt effect over noise floor, on 74 held-out frames.
  - **Retention of the default behaviour** (no condition) and robustness splits (clutter, occlusion, rotation).

**E1. Dense counterfactual hand data in BEHAVIOR, with prompt dropout and CFG (highest expected value)**
- Hypothesis: with ≥150 distinct scenes, each executed with *both* hands from the identical saved state, the hand
  label becomes necessary. Compliance then rises well above the 50% chance level, and CFG (w = 1.5-3) raises it
  further.
- Setup:
  1. Densely sample radio pose, table position, robot start and clutter. Use the 12-scene perturbation generator
     that already improved robustness (p = 0.04).
  2. For each sampled scene, run the scripted press with the left hand and with the right hand (and a no-lift
     variant if feasible). Label by *measured* proprioception and contact, STEER-style.
  3. Mix 50/50 with the 200 human demos, which are labelled by measured hand.
  4. Drop the prompt 15% of the time.
  5. Ablations: scene count {13, 50, 150+} at fixed total steps, to replicate the LangGap scaling and dilution
     curve; CFG w ∈ {1, 1.5, 2, 3}.
- Compute:
  - Scripted yield is 30-60%, so about 400-600 successful demos takes about 1-2 days of sim on the 3090.
  - pi0.5 LoRA fine-tuning at about 22.5 GB is borderline on 24 GB (openpi README; UNVERIFIED for our config). Use
    the cluster for full fine-tuning and for ablations: 3 scene counts x 2 seeds at 20-30k steps each.
- Risks:
  - Scripted motion differs in style from human motion, so the model may key on "scripted-looking" vs. "human-
    looking" instead of the label. Mitigate by balancing both hands within each source.
  - Low scripted yield for the left hand.
  - Hand choice may be physically infeasible for some radio poses. Filter those, and do not leave them as a
    redundant cue.

**E2. Visual annotation vs. language on the *same* counterfactual data (directly answers the mentors)**
- Hypothesis: an overlay drawn on the head-camera image is followed more reliably than the language label, and
  stays followed after fine-tuning. The overlay is a 2-D trace of the commanded gripper's path to the button, or a
  coloured marker on the commanded arm or target.
- Setup:
  - Same scenes and demos as E1. Arms: (i) language only, (ii) trace overlay only, (iii) both, (iv) neither.
  - Train with ground-truth traces from the sim. Test with ground-truth traces, then with perturbed or coarse traces
    (robustness of the interface).
  - Steerability probe: same state, overlay for the other hand.
  - PEEK and TraceVLA give overlay conventions to copy.
- Compute: same as E1 plus 1-2 extra fine-tunes. Rendering overlays is free with ground-truth poses and camera
  intrinsics.
- Risks:
  - The trace may make the task "too easy" (the mentors' triviality worry), because it is close to giving the
    action. Report a coarse-trace or point-only variant as well.
  - The overlay must also exist at deployment; plan a VLM or user source.

**E3. Training-free guidance and merging on existing checkpoints (cheapest, do first as a diagnostic)**
- Hypothesis:
  - (a) TF-CAG/CFG with the null prompt amplifies the existing small prompt effect, raising compliance somewhat.
  - (b) RETAIN-style interpolation toward `pi05_base`, LLM-only (α_l ∈ {0.25, 0.5, 0.75}), restores prompt
    sensitivity while keeping radio success.
- Setup:
  - Offline sensitivity ratio first, which costs minutes. Run closed-loop only for settings where the ratio rises
    above about 0.3.
  - Evaluate on ft-lang and the LoRA checkpoint.
- Compute: inference only; CFG doubles the forward passes. A few GPU-hours on the 3090.
- Risks:
  - If ∂v/∂ℓ ≈ 0, guidance just amplifies noise. Expect a null result, which is still a useful one: it shows
    guidance needs trained conditioning.
  - pi05_base and the BEHAVIOR checkpoint may sit in different basins (merging fails). Check linear-mode
    connectivity on the training loss first.

**E4. Preservation recipe for "hard task without forgetting the simple one"**
- Hypothesis: after E1/E2 produce a steerable policy, fine-tuning on a harder variant erodes steerability and
  default behaviour; replay and SAM limit the loss. The harder variant could be cluttered radio with avoidance, or
  radio among several distractor radios.
- Setup: continue training with
  - (i) plain SFT,
  - (ii) 20% replay of the E1 data,
  - (iii) SAM (ρ sweep {0.01, 0.05}) plus lower LR,
  - (iv) RETAIN merge of (i) with the E1 checkpoint,
  - (v) a per-variant LoRA expert (CORAL/TAIL-style).
  Measure hard-task success, compliance on the E1 probe, and default success.
- Compute: 5 fine-tunes x 2 seeds on the cluster; SAM is 2x.
- Risks: SAM in JAX/openpi needs a custom optax wrapper (low risk). The effect sizes may be within noise at 20
  rollouts, so plan 40 if the first 20 are close.

**E5. Distil the base model's conditional behaviour as a regulariser (exploratory)**
- Hypothesis: adding an M2Distill / LwF-style loss keeps the fine-tuned policy steerable. The loss matches the
  fine-tuned velocity field to `pi05_base` (or the E1 model) on *counterfactual prompts* over the fine-tuning images.
- Compute: about 1.5x training cost.
- Risks: the base model's actions on BEHAVIOR images may be poor, so the regulariser could pull toward bad actions.
  Restrict it to the action *difference* between prompts (a contrastive distillation of ∂v/∂ℓ), not the absolute
  action.

### (c) Open questions

1. What is the right pretrained reference for preservation? `pi05_base` follows language but has never seen R1Pro,
   while the BEHAVIOR checkpoint knows R1Pro but is prompt-blind. Can merging bridge two models that may not be
   linearly connected?
2. How many *distinct* counterfactual scenes does pi0.5 need before a how-level condition generalises to unseen
   scenes? LangGap suggests 50-150 per task; nobody has a scaling curve for bimanual how-level labels.
3. Is the hand choice even a good steering target? The How-level paper suggests "how" conditions remain hard; a
   *which object* / *where* condition may be the better first target (matches PLAN RQ1).
4. Do visual overlays generalise to annotations from a VLM at test time (PEEK says yes for paths and masks), or do
   they overfit to ground-truth rendering style?
5. Does SAM create grounding, or only preserve it? All evidence so far starts from a language-following base.
6. Does CFG on the condition trade off success (CFG lowers diversity; SAM paper: CFG −7.6 on training tasks)? Is
   there a w that improves compliance without hurting success?
7. Do RL fine-tuning results ("Simple Recipe", LIT #37) carry over, so that on-policy RL in BEHAVIOR keeps
   steerability better than SFT? This is a longer-term cluster project.

---

## Sources (beyond inline arXiv links)
- openpi: https://github.com/Physical-Intelligence/openpi
- PI KI blog: https://www.pi.website/research/knowledge_insulation
- LangGap code: https://github.com/YC11Hou/langgap
- CAST code: https://github.com/catglossop/CAST ; site https://cast-vla.github.io/
- LIBERO-CF site: https://vla-cf.github.io/
- RETAIN site: https://retain.yajatyadav.com/
- VLM2VLA site: https://vlm2vla.github.io/
- PEEK code: https://github.com/peek-robot/peek
- RoboEngine code: https://github.com/michaelyuancb/roboengine
- Continual VLA RL code: https://github.com/UT-Austin-RobIn/continual-vla-rl
- CORAL site: https://frontierrobo.github.io/CORAL
- HAMSTER site: https://hamster-robot.github.io/
- DynaGuide site: https://dynaguide.github.io/
- MimicGen code: https://github.com/NVlabs/mimicgen
- LIBERO code: https://github.com/Lifelong-Robot-Learning/LIBERO
- "Diversity is not all you need": I could not find a paper with this title in a robotics/language-conditioning
  context (UNVERIFIED / possibly misremembered), so it is not covered.
