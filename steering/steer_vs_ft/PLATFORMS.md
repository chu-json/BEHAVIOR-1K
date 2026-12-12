# Platforms for "steering vs fine-tuning" (research survey, 2026-12-11)

What we need: a released, competent policy (ideally diffusion or flow matching, so we can guide the
denoising) that does simple tabletop manipulation in a fast, scriptable simulator. We then add
obstacles, clutter and constraints to test inference-time steering against fine-tuning.

Machine budget: one RTX 3090, with about 14 GB free for us (another job often holds about 9 GB;
`nvidia-smi` showed 19.4 GB in use when this was written). 12 cores, 31 GB RAM, about 300 GB of
disk. Driver 580.

Method: I read the READMEs, docs, model cards and pyproject files, and shallow-cloned the source of
ToyBlocks (`6fcb877`, 2026-11-11) and maniflow-tb (`c04eab7`, 2026-11-05) into a scratch directory
to read the code. Nothing was installed or run. "Estimated" marks my own numbers; everything else is
quoted or read from the code.

---

## 1. Ai2 ToyBlocks + ManiFlow-tb (the lab's pick; covered in depth)

### 1.1 What it is
- **ToyBlocks** ([repo](https://github.com/allenai/ToyBlocks), [blog](https://allenai.org/blog/toyblocks),
  [docs](https://allenai.github.io/ToyBlocks/docs/user_guide/index.html)) is an open simulation framework
  for a Franka arm and blocks on a table. It includes procedural task generation (PDDL), scripted
  demonstration generation (FF planner + cuRobo v2), LeRobot recording, ManiFlow training and a
  GPU-parallel closed-loop evaluator. Code is Apache-2.0.
- **Sim engine:** Isaac Lab **2.3.2.post1** with Isaac Sim **5.1**, so the same Isaac Sim version as our
  `behavior` env. It needs Python 3.11, torch built for CUDA 12.8, and a driver of 570 or newer (we
  have 580).
- **Robot:** Franka FR3 with a Robotiq 2F-85 gripper, a front camera, and a wrist camera
  (640x360, resized to 224 for the policy). Control runs at 25 Hz: sim dt 1/100 with decimation 4.
- **Tasks:** stacking, unstacking, sorting and spelling with 3 goal blocks. Low-level skills are
  pick/place (table to block, block to table, and so on), flip (90-degree tip), in-place rotate, and
  move-to-side. Each scene holds **4-10 blocks**, so goal-irrelevant distractor blocks are already in
  the training distribution. Block sides are 3.1-5.0 cm, table height varies by ±4.8 cm, and there
  are 8 scene profiles.
- **Data** ([allenai/toyblocks-data](https://huggingface.co/datasets/allenai/toyblocks-data), ODC-BY):
  77,496 training and 6,000 validation episodes, split into Easy (readable letters, median plan
  3 steps, about 33 s), Medium (flip needed, about 81 s) and Hard (random orientation, about 87 s).
  Each validation set is 1,000 episodes covering 100 PDDL problems that never appear in training.
- **Speed:** datagen runs "hundreds of motion plans in parallel on a single GPU, up to 24x real
  time" with no rendering. Recording cameras makes each step about 1.5x slower. Eval runs up to 50
  envs per GPU in one Isaac scene, and the policy server answers all of them with one batched call.
  No eval wall-clock numbers are published.

### 1.2 The released policy: `allenai/maniflow-tb`
Sources: the [model card](https://huggingface.co/allenai/maniflow-tb) and `config.yaml`; code in
[maniflow-tb](https://github.com/allenai/maniflow-tb), Python package `hvla`.
- **Size:** 322.5M params in bf16, one 645 MB safetensors file (`checkpoints/steps_200000_model.safetensors`),
  plus `config.yaml` and `stats.json`. Apache-2.0. These are the final non-EMA weights after 200k
  steps on 8 GPUs at batch 128 per GPU.
- **Inputs:** front and wrist RGB at 224² through a fine-tuned CLIP ViT-B/16; a 9-d state
  (7 joint positions normalized to [-1,1] by q01/q99, raw gripper, and play-mode); the task string
  through T5-small (e.g. `pick`, `place on table`, `flip left`, `rotate cw`); and a **target heatmap**
  (a Gaussian at a pixel in the front image, encoded as tokens by the shared RGB encoder). No point
  cloud. Depth is supported but off.
- **Outputs:** a chunk of **horizon 50, of which 25 are executed** (1 s at 25 Hz). Each action is
  **9-d: 7 absolute joint-position targets** (normalized to [-1,1]), a gripper value (binarized on the
  server) and **play mode** (1 = play, 0 = pause, -1 = skill done). Play mode is fed back through
  the state. Actions are joint-space, not end-effector.
- **Algorithm:** ManiFlow, which is flow matching (75% of the batch) plus consistency training
  (25%) with an EMA teacher. The DiTX head has 12 layers, 8 heads, width 768, with AdaLN
  timestep/state conditioning and cross-attention to image, language and heatmap tokens. Inference
  uses **12 Euler steps**.
- **Reported results:** 128 held-out validation episodes, oracle high-level plan,
  3x expert timeout (194 s), 4 runs: **73/75/76/69 of 128 succeed (54-59%)**, with 30-38
  collisions per run. With the default 30 s limit, only 26-28 of 128 succeed. Two runs agree on only
  82-97 of 128 episodes because the sim is not deterministic. The blog quotes **80% success on atomic
  skills** in sim (81% on the real robot), and 55.5% for the hierarchical Molmo2 + ManiFlow system.
  The card does not say which validation set (Easy, Medium or Hard) the 128 episodes come from;
  each validation folder ships a `smoke_indices.json`.

### 1.3 The sampling loop, and where steering hooks in
Code: `maniflow-tb/hvla/model/modules/maniflow/flow_policy.py`, about 630 lines of plain PyTorch.
- `predict_action(obs)` encodes the observation once (`self.obs_encoder`), builds
  `cond_data = zeros(B, 50, 9)`, and calls `conditional_sample`. That function draws
  **`noise = torch.randn(B,50,9)`**, which is the only place randomness enters, and runs `sample_ode`.
- `sample_ode` is a plain Euler loop over `t_i = i/N`, with `target_t = dt` in "relative" mode:
  ```python
  for i in range(N):                       # N = 12
      pred = self.model(x, ti, target_t=dt, rgb_cond=..., state_emb=..., lang_cond=..., heatmap_cond=...)
      x = x + pred * dt
  ```
  The model predicts a velocity (consistency-trained, so `x1_hat = x + (1 - t) * pred` is a usable
  clean estimate at every step). The output is `action_pred[:, 0:25]` (n_obs_steps = 1).
- **Steering hooks:** (a) replace `conditional_sample` or `sample_ode` with a guided version, e.g.
  `x += dt * (pred - λ ∇_x C(x1_hat))` (DPS or universal-guidance style), or projection/inpainting
  of fixed waypoints. (b) **Best-of-N:** tile the batch by N, score `x1_hat`, keep the best. The
  encoder output can be reused by repeating its tokens. (c) **Goal specification is native:** the
  target heatmap pixel and the skill string are inputs, so moving the target pixel is a built-in
  "where" steering channel.
- **There is already a monkey-patch precedent:** `ToyBlocks/src/toyblocks/serving/serve_maniflow_policy.py::_patch_replicate_noise`
  overrides `policy.conditional_sample` (`--replicate-noise`). A guided sampler can be patched in
  the same way inside our own server subclass, with no edits to upstream files. The server runs
  inference under `torch.no_grad()` and bf16 autocast (around line 509), so a gradient-guided
  sampler needs its own `torch.enable_grad()` block.
- **Joint-space costs:** actions are normalized absolute joint targets. Denormalize them with
  `actions_min + (a + 1) / 2 * denom`, using the stats from `stats.json`, before computing a
  Cartesian cost. **cuRobo v2 is already a dependency** (vecgen extra): its differentiable FK and its
  robot-sphere vs. cuboid-world collision cost (`RobotSceneCollision`, used in
  `vecgen/planner/pool.py`) can serve directly as the obstacle-avoidance cost C(x).
- **Seeding:** the server calls `torch.manual_seed` per episode (`__episode_seed__`). That gives
  same-noise pairing across conditions, but sim nondeterminism still flips outcomes, so we need
  plenty of paired rollouts (at least 20 per condition; more here).

### 1.4 How the eval harness drives the policy
Docs: [Policy Evaluation](https://allenai.github.io/ToyBlocks/docs/user_guide/workflows/evaluations.html),
`docs/.../evals/launch_eval.md`.
- `scripts/launch_eval.py --policy maniflow` launches `scripts/eval/run_eval_pipeline.sh`, which
  starts: a policy server (`toyblocks.serving.serve_maniflow_policy --hl oracle`, a WebSocket on
  port 8000); task codegen from the dataset (`generate_task_from_dataset.py`, which produces
  `src/toyblocks/tasks/autogen/<slug>`); an HTTP episode queue (`serve_episode_queue.py`, port 8001,
  one setup per recorded episode); and `evaluate.py` workers. On one GPU, the server and the worker
  share GPU 0.
- **HL oracle** (`src/toyblocks/eval/oracle/hl_policy.py`): an FF plan of the episode's PDDL goal is
  turned into per-tick strings such as `pick 320,180`, `place on table 410,200`, `flip 310,195 left`
  and `done`. The pixel is projected from the live block pose with the front camera's intrinsics.
  The oracle advances when the step's effect predicates hold in sim. ManiFlow receives the string
  minus the coordinates (`action_only`) plus a heatmap at that pixel. So the "skill API" is
  pick / place / place on table / flip / rotate, sequenced by the oracle.
- **Scoring:** success means every PDDL goal conjunct holds, the goal blocks have settled and the
  gripper is open. `partial_progress = (CT - IT) / (GT - IT)` is computed automatically per
  conjunct. **`--collision end` (default):** any non-target block that moves more than 2 cm or 15
  degrees counts as a collision and ends the episode as a failure, which gives a ready-made clutter
  metric. Use `--expert-timeout-scale 3.0`. `--init-after-hl-action` starts episodes mid-plan, which
  is useful for single-skill evaluations.
- **Outputs:** `eval_results.json`, `eval_episodes.json` (per episode, with a per-conjunct trace),
  `skill_success.json`, optional per-step CSVs (`--save_step_metrics`), and LeRobot recordings plus
  videos of the rollouts.
- **Custom PDDL scenes** go through `scripts/generate_task_from_pddl.py`, which samples reset states
  from `:init`, followed by `evaluate.py --task <slug>-v0` directly. The docs say `launch_eval.py`
  does not support this path yet ("will be fixed by December 2026").

### 1.5 Adding a 4th object, obstacles, clutter, contacts
- **Distractor blocks (easiest, in distribution):** PDDL problems list extra blocks, e.g.
  `src/toyblocks/tamp/blocks/problems/red_stack3_3dist.pddl` and `red_stack3_15dist.pddl`, and
  `tamp/blocks/distractors.py` holds the color and letter distractor pool. Codegen spawns every
  block named in the problem or dataset.
- **Placing an obstacle in the path:** each queue setup is JSON (`objects: {name: {position,
  quaternion}}`, robot joints, table height), and `episode_queue.apply_setup` writes it into the sim.
  To move an existing distractor between the robot and its target, edit the setups, either with a
  small wrapper around `serve_episode_queue.py` or by filtering the parquet. Validation scenes
  already have 4-10 blocks, so this needs no codegen change. Blocks the setup does not list stay at
  their spawn positions (x = i + 1 m, i.e. parked off the table).
- **A new non-block obstacle** (a wall, a tall box, a keep-out region): the generated env's
  `_setup_scene_objects` (template in `tamp/blocks/template/codegen.py`, around lines 1386-1500)
  calls `toyblocks.utils.rigid_objects.create_cuboid(prim_path="/World/envs/env_.*/<name>", size=...,
  ...)`. Add one more cuboid there (in a generated package or our own subclass) and add it to the
  setup. For datagen, the cuRobo world is a set of per-env cuboid tensors
  (`CuroboPlannerPool.set_worlds_tensor`), so the obstacle has to be added there too.
- **Contacts and collisions:** hand-written tasks (`tasks/flip`, `tasks/align`, `tasks/rotate`) already
  attach Isaac Lab `ContactSensorCfg` to the fingers (`self.scene.sensors["contact:finger_*"]`), and
  `tasks/reach` uses `collision_force_threshold`. The same pattern can be added to a generated task
  for robot-link vs. obstacle forces. Without code changes, the eval's block-displacement collision
  monitor (`eval/run_eval.py::_CollisionMonitor`) and per-step EE/joint metrics are available.
  Robot-vs-obstacle penetration can also be computed offline from logged joints using cuRobo's
  sphere model (`vecgen/planner/configs/robot/fr3_model_full_robotiq_2f85_collision_spheres.yml`).

### 1.6 Demo generator, for clutter specialist demos and fine-tuning data
- Pipeline: `scripts/datagen/run_datagen_pipeline.py` runs task gen (`scripts/task_gen/*.py`: pnp,
  stack_three, flip, rotate, search), then env gen (`generate_task_from_pddl.py`, reset states),
  then vecgen execution (`scripts/vecgen/run.py`: FF plan, batched skills `vecgen/skills/{pnp,flip,rotate}.py`
  with cuRobo IK/motion planning and per-env collision worlds, verify, retry), then render (cameras
  are added only at this stage; `--render-pass flags.yaml[:N]`), then merge into one LeRobot dataset.
- Quick start (README):
  ```bash
  python scripts/datagen/run_datagen_pipeline.py --experiment-id my_first_run --output-root data \
      --task-gen-script scripts/task_gen/stack_three.py --task-gen-count 2 \
      --env-per-problem 8 --num-envs 8 --exec-num-envs 8 --vecgen-problems-per-env 1 \
      --render-pass src/toyblocks/domain_randomization/flags/render_flags_plain.yaml
  ```
- Measured on an RTX 5090: **render peaks at 7.7 GB of VRAM and vecgen execution at 5.2 GB**. Host
  RAM and disk run out before VRAM does. The default render flags also use the Laval HDRI set,
  which must be requested separately; `render_flags_plain.yaml` avoids it.
- **TAMPER** (`docs/tamper.md`, `scripts/datagen/run_tamper_pipeline.py`) captures the states where a
  policy failed and plans expert recoveries from them. This is a built-in DAgger-like source of
  fine-tuning data, and a natural baseline next to steering.
- Adding a skill: `docs/.../datagen/adding_a_skill.md`. There is no plugin registry; skills are
  hard-coded branches in `symbolic/programs.py` and `scripts/vecgen/run.py`.

### 1.7 Training and fine-tuning ManiFlow
- `python maniflow-tb/scripts/train_maniflow.py --data_root_dir <lerobot ds> --pretrained_checkpoint
  maniflow-tb/checkpoints/steps_200000_model.safetensors --dbs <B> --num_gpus_per_node 1 ...`
  `--pretrained_checkpoint` initializes the weights at step 0 without optimizer state.
  `--freeze_rgb_backbone` exists; `--max_episodes` and `--duration` set the data cap and step count.
  Debug example from the README: `--duration 100 --dbs 4 --num_workers 0 --max_episodes 500`.
- **VRAM (estimated):** the default `--dbs 128` assumes large GPUs. A full fine-tune of 322M params
  with AdamW and bf16 autocast (fp32 master weights plus Adam state is about 5 GB, before
  activations for 2x197 ViT tokens) should fit in about 14 GB at `--dbs 8-16`, more easily with a
  frozen RGB backbone. This needs a measurement. The dataloader decodes video with TorchCodec and
  needs the FFmpeg shared libraries. A ToyBlocks PPO script (`scripts/ppo_fast.py`, `rl/agents.py`)
  also exists, but the blog says integrated RL is not part of the release.

### 1.8 Install footprint and coexistence with our Isaac Sim 5.1 env
- **Use a separate uv venv. Do not install into conda `behavior`.** ToyBlocks pins `isaaclab==2.3.2.post1`
  (pip `isaacsim` from pypi.nvidia.com), numpy 1.26.4, lerobot **0.4.3** (we have 0.5.2 elsewhere),
  torch cu128, gymnasium 1.2.0, transformers<5.18 and a long list of uv overrides. The two envs share
  no files except Isaac's user caches (`~/.cache/ov`, `~/.local/share/ov`) and `~/.toyblocks` (assets).
  Avoid running both sims on the GPU at the same time.
- Disk (estimated): venv with Isaac Sim pip, torch and cuRobo is about 20-25 GB; assets 0.28 GB plus
  the 1.8 GB Poly Haven HDRI pool; checkpoint 0.65 GB. **The eval dataset is large**: Easy_Val_1k is
  78 GB, of which 76.8 GB is video; `data/` is only 1.2 GB and `meta/` 24 MB. Medium/Hard Val are
  190-211 GB each, and the training sets are 1.7 TB or more. The eval queue needs only the parquet
  columns (joint state, block poses, `pddl_goal`). Videos are used only for the W&B expert clips, so
  download **data + meta only**. That should work, but check it; the loader warns rather than fails
  when expert videos are missing.
- **GPU (estimated):** policy server inference is about 2-4 GB (645 MB of weights, T5-small, CLIP,
  batch of about 50). The Isaac Lab eval worker with 2 cameras per env needs several GB, growing with
  `--num-envs`. The defaults (50 envs) target 32 GB cards, tested on a 5090. On our ~14 GB, start
  with `--num-envs 8-16`.
- Risks: (1) **young, fast-moving code.** The second release is due within weeks, so pin the commits
  (`ToyBlocks@6fcb877`, `maniflow-tb@c04eab7`). The pipeline refuses a mismatched submodule commit.
  (2) Non-determinism: about 25% of episodes flip between identical runs, so we need large N and
  paired seeds. (3) **The baseline is mid-range**: 57% whole-task. For clean steering signal, use
  Easy-set or single-skill episodes (`--init-after-hl-action`; atomic skills are about 80%).
  (4) Long episodes: 30-90 s of sim time at 3x the expert timeout, so throughput depends on
  `--num-envs`. (5) The Laval HDRI is not redistributable; only rendering for new datagen needs it.

---

## 2. LIBERO + `pi05_libero` (openpi), with LIBERO-Plus / LIBERO-PRO for shift (brief)
- **Sim:** robosuite/MuJoCo, a pip install that runs on CPU and is fast. Scenes are defined in
  **BDDL** files, so adding objects or obstacles means editing a text file.
- **Policy:** `pi05_libero` (pi0.5, about 3B, flow-matching action expert, 10 steps;
  `gs://openpi-assets/checkpoints/pi05_libero`). Reported results: **98.8 / 98.2 / 98.0 / 92.4,
  average 96.85%** on Spatial / Object / Goal / Long
  ([openpi LIBERO README](https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero)).
  openpi lists inference at more than 8 GB. PyTorch ports of pi0 and pi0.5 exist (validated on
  LIBERO), which makes editing the denoising loop easier than in JAX. We already have openpi venvs
  and the Comet experience.
- **Shift suites:** [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) has 7 perturbation axes
  (camera, robot init, language, light, background, noise, layout) and is a drop-in replacement for
  `libero`. A secondary source puts pi0.5 at 96.9 → 85.7%; I did not check this against the paper.
  [LIBERO-PRO](https://arxiv.org/abs/2510.03827) perturbs objects, positions, instructions and
  environments; it reports pi0.5 keeping some success up to 0.4 units of displacement while pi0 and
  OpenVLA collapse.
- **Commands (openpi):**
  `uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=gs://openpi-assets/checkpoints/pi05_libero`,
  then the `examples/libero` client (Docker recommended).
- **Pros:** high competence, cheap and fast rollouts, trivial obstacle injection, a well-known
  benchmark. **Cons:** a 3B VLA uses about 8-11 GB of VRAM, slow per-step guidance, LIBERO is
  saturated and memorization-prone (which also makes the shift easy to show), and the model is not
  diffusion-from-scratch.

## 3. DROID sim-evals / PolaRiS + `pi05_droid` (brief)
- [sim-evals](https://github.com/arhanjain/sim-evals) runs on Isaac Lab **2.2.0** (Isaac Sim 5.0),
  torch cu118, with 3 scenes (`--scene 1|2|3`). It is served by openpi
  `pi05_droid_jointpos_polaris` (`gs://openpi-assets/checkpoints/pi05_droid_jointpos`) with
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.5`. The README reports no success numbers. Last commit Feb 2026.
  Commands: `uv sync`; `uvx hf download owhan/DROID-sim-environments --repo-type dataset --local-dir assets`;
  `python run_eval.py --episodes N --scene K --headless`.
- [PolaRiS](https://github.com/arhanjain/polaris) ([paper](https://arxiv.org/abs/2512.16881)) is its
  successor: Gaussian-splat real-to-sim scenes, Isaac Lab **2.3.0**, environments under 2 GB.
  "Both the policy server and evaluation process should fit onto a single GPU (tested on RTX 3090)."
  It needs CUDA 13 torch by default (it can be downgraded) and nvcc for the splat kernels. Its
  rubric gives success and progress.
- **Pros:** a real-world-trained generalist (pi0.5 flow matching), and the pairing of real-world
  relevance with sim. **Cons:** single-env, slow rendering, splat backgrounds are static so adding
  obstacles is harder (meshes can be added, but they won't match the splat look), a separate Isaac
  Lab version, JAX memory contention, and modest, unverified base success.

## 4. Other candidates (one line each)
- **Cosmos Policy** (NVIDIA, [paper](https://arxiv.org/abs/2601.16163)): built on Cosmos-Predict2-2B
  video diffusion, LIBERO 98.5%, RoboCasa 67.1%, code and models said to be released. A diffusion
  model, so guidance is possible, but 2B video diffusion is too heavy and slow for our 14 GB budget
  and many rollouts.
- **SimplerEnv** (ManiSkill real-to-sim; WidowX/Google robot) with Octo (small diffusion head,
  fits easily), OpenVLA (autoregressive 7B) or pi0 ports: base competence is low to moderate on
  WidowX tasks, and the scenes are hard to edit.
- **RoboCasa / robosuite / MimicGen:** released BC/diffusion checkpoints exist, but competence is
  modest (RoboCasa about 30-67%) and most use needs our own training.
- **ManiSkill3:** a very fast GPU-parallel sim with diffusion policy baselines, but as training code
  rather than strong released checkpoints. A good option if we accept training our own base policy.

---

## Ranking for our purpose

1. **ToyBlocks + ManiFlow-tb.**
   - Pros:
     - The policy is a released PyTorch flow/consistency policy with a 12-step Euler loop that is
       easy to patch, small (322M, 645 MB), and batched.
     - Distractor clutter, a collision metric and PDDL partial progress come built in.
     - cuRobo supplies differentiable FK and collision costs for guidance, plus scripted expert demos
       (vecgen, TAMPER) for the fine-tuning arm.
     - Fine-tuning code (`--pretrained_checkpoint`) is included.
     - Same Isaac Sim 5.1 version, and GPU-parallel eval.
   - Costs:
     - Moderate baseline (57% whole-task, about 80% per skill).
     - Sim nondeterminism.
     - Big validation data (download data/meta only).
     - Churn from a young codebase.
   - This is the only candidate where *every* arm of the study (guided sampling, best-of-N, goal
     specification via the heatmap, avoidance regions, scripted fine-tuning data) is available
     without training a base policy.
2. **LIBERO (+ LIBERO-Plus/PRO) + pi05_libero.**
   - Pros: highest base competence (about 97%), cheapest sim, BDDL obstacle edits, existing openpi
     know-how.
   - Costs: a 3B VLA (8-11 GB, slow per guided step). Fine-tuning pi0.5 needs LoRA with more than
     22.5 GB, so it does not fit; we would need a smaller fine-tuned variant or a PyTorch port.
   - Best fallback, or a second platform to show generality.
3. **PolaRiS / DROID sim-evals + pi05_droid.**
   - Pros: a real-world generalist, and it fits on a 3090.
   - Costs: single-env and slow, harder obstacle injection, a different Isaac Lab version.
   - Good for a final "does steering transfer to a generalist" demonstration, not for the main loop.

## First steps for ToyBlocks (do not run until approved; venv and data go under /home/behavior/ext)
```bash
cd /home/behavior/ext && git clone https://github.com/allenai/ToyBlocks.git toyblocks && cd toyblocks
git checkout 6fcb877 && git submodule update --init --recursive      # curobo, maniflow-tb, molmo2, agentic_robotics
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev,isaac,torch-cu128,vecgen,maniflow]"         # separate from conda 'behavior'
export OMNI_KIT_ACCEPT_EULA=YES
get-toyblocks-assets --asset-manifest asset_manifest.json            # ~2.1 GB into ~/.toyblocks
pytest tests/install && pytest tests/install --install-gpu           # sanity (Isaac + cuRobo + vecgen)
hf download allenai/maniflow-tb --local-dir checkpoints/maniflow-tb  # 645 MB
# eval data: Easy val, parquet + meta only (~1.2 GB instead of 78 GB)
hf download allenai/toyblocks-data --repo-type dataset --local-dir data/toyblocks-data \
    --include "Easy/Val/Easy_Val_1k/data/*" "Easy/Val/Easy_Val_1k/meta/*" "Easy/Val/Easy_Val_1k/*.json"
# smoke test (10 eps, 2 envs, 3 s) then a small real run sized for ~14 GB
python scripts/launch_eval.py --smoke-test --policy maniflow \
    --model-path checkpoints/maniflow-tb/checkpoints/steps_200000_model.safetensors \
    --dataset-path data/toyblocks-data/Easy/Val/Easy_Val_1k
python scripts/launch_eval.py --policy maniflow --num-envs 8 --expert-timeout-scale 3.0 \
    --episode-indices "0-63" --save_step_metrics \
    --model-path checkpoints/maniflow-tb/checkpoints/steps_200000_model.safetensors \
    --dataset-path data/toyblocks-data/Easy/Val/Easy_Val_1k
```
(`--save_step_metrics` is an `evaluate.py` flag and may not be accepted by `launch_eval.py`. Check
with `--dry-run` first.)

Then:
1. Measure VRAM and wall-clock per episode at `--num-envs` 8 and 16.
2. Write `steering/steer_vs_ft/` code that subclasses the ManiFlow server, patches
   `conditional_sample` (best-of-N first, then cuRobo-cost guidance on `x1_hat`), and adds a
   setup-editing episode queue that moves a distractor into the path.
3. Run 20 or more paired (episode, seed) rollouts per condition.

## Sources
- ToyBlocks: https://github.com/allenai/ToyBlocks · https://allenai.org/blog/toyblocks · https://allenai.github.io/ToyBlocks/docs/user_guide/index.html
- ManiFlow-tb: https://huggingface.co/allenai/maniflow-tb · https://github.com/allenai/maniflow-tb · data https://huggingface.co/datasets/allenai/toyblocks-data · ManiFlow paper site https://maniflow-policy.github.io/
- openpi: https://github.com/Physical-Intelligence/openpi (LIBERO results in examples/libero/README.md)
- DROID sim evals: https://github.com/arhanjain/sim-evals · PolaRiS https://github.com/arhanjain/polaris · https://arxiv.org/abs/2512.16881 · https://droid-dataset.github.io/
- LIBERO-Plus: https://github.com/sylvestf/LIBERO-plus · https://arxiv.org/abs/2510.13626 · LIBERO-PRO: https://arxiv.org/abs/2510.03827
- Cosmos Policy: https://arxiv.org/abs/2601.16163 · https://research.nvidia.com/labs/dir/cosmos-policy/

---

## Update 2026-12-12: second platform

Goal: choose a **second policy family and simulator**, so that conclusions about steering vs fine-tuning hold
beyond one block-stacking policy (ManiFlow-TB). Constraints are unchanged: one RTX 3090 (24 GB, often only
about 14 GB free), 31 GB RAM, about 270 GB free disk. Method: web reading only (READMEs, model cards, docs,
papers). Nothing was installed, downloaded or run. "Est." means my own estimate. "UNVERIFIED" means a
secondary source or search snippet that I did not confirm on the primary page.

### 0. Corrections to the 2026-12-11 sections above
- **pi0.5 LoRA does fit on our 3090.** openpi's README lists ">22.5 GB" for LoRA, but we measured it
  ourselves (steering/NOTES.md, ft-radio, 2026-11-20): openpi JAX LoRA on pi0.5 with bf16 and remat,
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`. At **batch 16 the peak was 17.8 GiB, 6.8 s/step, about 2.4
  samples/s**; batch 32 fits at the limit. That run had 3 cameras, and LIBERO has 2, so LIBERO should
  need slightly less. Throughput is the real limit: about 85k samples in 10 h. Ranking item 2 above
  ("does not fit") is therefore wrong. The cost is **time**, and it only fits when the GPU is otherwise free.
- **Cosmos Policy is lighter than I said.** The official README gives **6.8 GB of VRAM for LIBERO
  inference** and 8.9 GB for RoboCasa (direct policy, no planning, bf16). Latency is about 390 ms per
  16-step chunk (Table 5 of arXiv:2603.22078). Inference is feasible. **Training is not** (the README
  recommends 8x80 GB).
- openpi's **PyTorch backend** (Sep 2025) supports pi0 and pi0.5 inference and full fine-tuning, but **not
  LoRA, not mixed precision, and not pi0-FAST** (openpi README, 2026-12). LeRobot's PyTorch `pi05` port
  **does support PEFT/LoRA** (`--peft.method_type=LORA`, with default target modules for pi0/pi0.5),
  bf16 and gradient checkpointing. I found no published 24 GB memory figure for it, so we would need to
  measure.

### 1. What "CyberWAM" is
[xiaomi-research/cyberwam](https://github.com/xiaomi-research/cyberwam) (Apache-2.0, updated about
2026-11-13) is Xiaomi's **world-action model for the BEHAVIOR-1K 2026 challenge**: 100 full-length tasks on
the R1 Pro.
- **Architecture:** built on FastWAM. A Wan2.2-TI2V-5B video expert plus a 1B action expert in a
  Mixture-of-Transformers, with DINOv3 features. It jointly denoises future RGB, point maps, DINO features
  and a 2.1 s chunk of 23-d actions, with 20 sampling steps by default.
- **Result:** Q = 0.606 (412/1000 successes) on the public test rollouts, against 0.246 for the FastWAM
  RGB-only baseline.
- **Release status:** the checkpoint (`model_a`, step 115,884) is marked **"coming soon"**, and the
  tech report is hosted on xiaomi-research.github.io.
- **Relevance to us:** high, because it is the strongest known BEHAVIOR policy, the platform where we
  found fine-tuned pi0.5 instruction-blind on the radio task, and it is diffusion-based, so it can be
  guided.
- **Feasibility:** about 6B+ parameters with 20 steps, alongside OmniGibson (about 11 GB at full
  resolution). That will not fit together on our 3090 (est.), and fine-tuning is out of reach. **Watch
  item, not a platform**: if the weights appear, a zero-shot "does steering help a WAM on radio"
  check is worth one afternoon.

### 2. Candidate facts (checked 2026-12-12)

**pi0 / pi0.5 / pi0-FAST (openpi, Apache-2.0; PaliGemma licence for the VLM weights)**
- **Checkpoints:** `pi05_libero`, `pi05_droid`, `pi0_droid`, `pi0_fast_droid`, `pi0_base`/`pi05_base`/
  `pi0_fast_base`, plus the PolaRiS-co-trained `pi05_droid_jointpos_polaris` (and pi0, pi0-FAST,
  PaliGemma variants) listed in the [PolaRiS repo](https://github.com/arhanjain/polaris).
- **LeRobot mirrors:** `lerobot/pi05_libero_finetuned` and `lerobot/pi05_libero_base`.
- **Action heads:** pi0 and pi0.5 use a **flow-matching action expert** (about 300M parameters, 10 Euler
  steps, chunk 50), so they can be guided. pi0-FAST is **autoregressive** (FAST tokens), so it cannot be
  guided. Having both heads in the same family is useful as a control: does steering need a
  continuous head?
- **LIBERO clean results:** pi0.5 scores 98.8 / 98.2 / 98.0 / 92.4, an average of 96.85 (openpi). The
  LeRobot reproduction scores 97.5.
- **LIBERO-Plus results** (arXiv:2603.22078, Table): pi0.5 drops to 85.7 total (layout 85.7, camera 75.4,
  robot-init 77.5). pi0 drops to 53.6 (69.4 on rerun), and pi0-FAST to 61.6.
- **LIBERO-PRO position shift:** pi0.5 keeps 0.08-0.38, while pi0 and OpenVLA fall to 0.
- **VRAM:** inference needs more than 8 GB (openpi). Latency is 63 ms per 50-step chunk (2603.22078, GPU
  unnamed). LoRA training was measured by us (see §0).
- **DROID in simulation:**
  - [sim-evals](https://github.com/arhanjain/sim-evals) has 3 scenes (Isaac Lab 2.2).
  - [PolaRiS](https://github.com/arhanjain/polaris) is MIT-licensed and has 6 environments
    (BlockStackKitchen, FoodBussing, PanClean, MoveLatteCup, OrganizeTools, TapeIntoContainer). The
    server and the sim together are "tested on RTX 3090". It runs `num_envs=1`, gives a 0-1 progress
    score plus success, and correlates with real-world results at about r = 0.9. **The paper's text
    gives no absolute success rates** (they appear only in figures), and the checkpoints are co-trained
    for 1k steps with 10% sim data.
  - [RoboArena](https://robo-arena.github.io/) is a distributed **real-world** evaluation, so it is not a
    simulator for us.

**World-action models with open weights** (all diffusion/flow, so in principle guidable)

| model | weights | size | sims | clean | VRAM / latency | notes |
|---|---|---|---|---|---|---|
| Cosmos Policy (NVIDIA, Jan 2026) | `nvidia/Cosmos-Policy-LIBERO-Predict2-2B`, `-RoboCasa-` | 2B video diffusion | LIBERO, RoboCasa | LIBERO 98.5, RoboCasa 67.1 (71.1 with Predict2.5); LIBERO-Plus 82.2 total, layout 82.2 | **6.8 GB** inference, 390 ms per chunk | training needs 8x80 GB |
| Fast-WAM ([repo](https://github.com/yuantianyuan01/FastWAM), Mar 2026) | `yuanty/fastwam` (LIBERO 2-cam, LIBERO IDM, RoboTwin 3-cam) | about 6B (Wan2.2 DiT) | LIBERO, RoboTwin | LIBERO 97.8-98.6; RoboTwin-Plus clean 91.2, layout 83.2 | 110 ms per chunk on an **RTX 4090** (after speed-up); VRAM not given (est. 14-18 GB bf16) | the clean-only LIBERO checkpoint collapses on LIBERO-Plus (51.5) |
| LingBot-VA ([repo](https://github.com/robbyant/lingbot-va), RSS 2026, Apache-2.0) | base, RoboTwin, LIBERO-Long | 5.3B, AR video diffusion | LIBERO, RoboTwin | RoboTwin Easy 92.9 / Hard 91.6; LIBERO 98.5 | about 24 GB with CPU offload; 5.2 s per chunk in the RoboTwin setting | too slow for sweeps; LeRobot has a PEFT guide |
| Motus (Dec 2025) | released | Wan2.2-5B based | RoboTwin | RoboTwin-Plus 87.0 clean / 82.8 layout | 1.2 s per chunk | |
| GE-Act | released | 2.2B | LIBERO | LIBERO-Plus 80.3 | 300 ms | |
| OpenWAM (Stanford, Oct 2026) | video weights released; policy weights unclear | 5B video + 2B action, latent flow matching | LIBERO | LIBERO 96.8-98.6 | not given | pretraining used 32 B200 |
| DreamZero (NVIDIA GEAR, Feb 2026) | `GEAR-Dreams/DreamZero-DROID` | 14B | DROID (real), no sim checkpoint | n/a | far beyond a 3090 | excluded |
| Verne V0.5 | gated | 8.2B (17 GB bf16) | LIBERO, RoboTwin | RoboTwin 81.0 / 73.4 (vendor-reported, UNVERIFIED) | at least 17 GB weights | |

Verdict on WAMs: **Cosmos Policy is the only WAM whose inference fits comfortably next to a sim on our
GPU, and no WAM can be fine-tuned on one 3090.** WAMs are useful as **steering-only** arms (sampler
guidance, plus their built-in planning via a learned value / world model), not as fine-tune arms. UniPi-
style video-planner policies without released manipulation-sim checkpoints were not considered.

**Other open generalists with continuous heads**
- **GR00T N1.7** ([Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T); code Apache-2.0, weights under the
  NVIDIA Open Model License).
  - About 3B parameters, a Cosmos-Reason2-2B backbone and a **flow-matching DiT** action head (16
    layers, horizon 40).
  - Checkpoints: `GR00T-N1.7-3B`, `-LIBERO` (97.65 / 98.45 / 97.5 / 94.35), `-DROID`,
    `-SimplerEnv-Bridge`, `-SimplerEnv-Fractal`. It ships eval for LIBERO, SimplerEnv, RoboCasa (+ GR1
    tabletop) and RoboLab.
  - Inference needs **16 GB or more**. Fine-tuning recommends 40 GB or more. N1.5 on 24 GB needed
    `--no-tune_diffusion_model`, which freezes exactly the head we would fine-tune. Steering-only on
    our machine.
- **SmolVLA** (LeRobot, about 450M, flow-matching expert).
  - `HuggingFaceVLA/smolvla_libero`. The paper reports LIBERO 87 / 52 / 70 / 64 (avg 68), and the
    numbers are inconsistent across sources.
  - Full fine-tuning fits in **under 6 GB** (community run on a 6 GB laptop GPU).
  - Cheap, but the base competence is too low and too noisy to serve as the main policy. It is a useful
    "small policy" point on a scaling axis.
- **X-VLA-0.9B** (ICLR 2026, Apache-2.0, flow matching with 10 steps, chunk 32, pure Transformer with soft
  prompts).
  - `lerobot/xvla-libero` (93-98% on LIBERO), `lerobot/xvla-widowx` (Simpler-WidowX 96%),
    `2toINF/X-VLA-RoboTwin2`, `lerobot/xvla-google-robot`, and `xvla-base`.
  - LIBERO-Plus 71.4 total (layout 71.8). RoboTwin-Plus clean 65.6 / layout 34.8.
  - Latency 195 ms per chunk. Fine-tuning 0.9B in bf16 should fit on 24 GB (est. 10-16 GB at a small
    batch).
- **RDT-1B** (diffusion, 1.2B, bimanual): ManiSkill fine-tuned weights (PickCube 77%, StackCube 74%).
  RoboTwin 2.0 baseline (clean to hard drop 20.8-28.2 points depending on paper version).
- **Octo** (93M, diffusion head): fits trivially, but SimplerEnv competence is low.
- **OpenVLA-OFT:** the released head is an **L1 regression head with parallel decoding**, so there is no
  sampler to guide (only goal/prompt steering and best-of-N with noise injection). LIBERO-Plus ships
  OFT "mix-SFT" weights trained on perturbed data, which is a ready-made "fine-tuned for robustness"
  comparison point.

**Benchmarks with controllable perturbation axes**
- **LIBERO-Plus** ([repo](https://github.com/sylvestf/LIBERO-plus), CVPR 2026, a drop-in replacement for
  `libero`).
  - 7 axes (layout/distractors, camera, robot init, language, light, background, noise), 21 sub-dimensions,
    10,030 task instances.
  - Difficulty levels 1-5 per task in `task_classification.json`. Levels are model-derived, so they are
    not a physical dial.
  - Releases **training data** (RLDS + LeRobot) for perturbed scenes, which gives a ready fine-tuning set.
    Licence not stated.
- **LIBERO-PRO** ([repo](https://github.com/Zxy-MLlab/LIBERO-PRO)): object, **position (graded
  displacement)**, instruction and environment perturbations, one active at a time. Position is the axis
  on which pi0.5 degrades gracefully (good dynamic range for steering).
- **Our own BDDL edits** in LIBERO (add a fixture or obstacle, move a region) remain the cleanest way to
  build **held-out constraint shifts** with a physical dial (obstacle height or offset), the analogue of
  our ToyBlocks generator v2.
- **RoboTwin 2.0** ([repo](https://github.com/RoboTwin-Platform/RoboTwin), MIT; SAPIEN, bimanual AgileX
  Aloha; 50 tasks).
  - "Easy" (clean) vs "Hard" (cluttered table with distractors drawn from its object library, plus
    textures, lighting and table height), toggled per item in the task config (`demo_randomized`).
  - Built-in **scripted expert data generator** (code-generated, like ToyBlocks vecgen) for fine-tuning
    data.
  - Released co-train checkpoints sit in `TianxingChen/RoboTwin2.0/cotrain_ckpt`. The "RoboTwin
    2.0-Plus" 7-axis variant comes from arXiv:2603.22078 (Huawei); I did not check whether its code is
    released.
- **ManiSkill3:** fast GPU-parallel procedural scenes, but no strong released generalist checkpoints. RGB
  diffusion policy is weak on StackCube (issue #1325). Only worth it if we train our own base.
- **SimplerEnv:** good checkpoints (GR00T N1.7 Bridge/Fractal, X-VLA WidowX), but visual-matching scenes
  make adding obstacles awkward.
- **RoboCasa:** GR00T and pi0.5 checkpoints exist and OmniGuide reported there (pi0.5 / GR00T N1.6). Base
  success is moderate and kitchens are heavy. A good comparability point, not a main loop.

### 3. Ranking for the second platform

**1. LIBERO (+ LIBERO-Plus layout, LIBERO-PRO position, our own BDDL obstacle edits) with pi0.5 as the main
policy and a same-harness architecture panel (X-VLA-0.9B, Cosmos-Policy-2B WAM, GR00T N1.7, SmolVLA).**
- **Why first:** it is the only option where **one simulator and one eval harness (LeRobot `lerobot-eval`
  or openpi clients) carry several architectures with released weights**: a VLM+flow expert (pi0.5), a
  pure-Transformer flow policy (X-VLA), a video-diffusion WAM (Cosmos Policy) and a flow DiT (GR00T).
  That turns "architecture" into a measured axis rather than a hand-wave. It is also where most
  competitor work runs (VLS on LIBERO-PRO, ReSteer, DeLock, RETAIN and the LIBERO-Plus forgetting study
  in LITERATURE.md), so our numbers are directly comparable. MuJoCo on CPU, so rollouts are cheap and
  can run in parallel while the GPU serves the policy.
- **Sampler guidance:** pi0.5 is 10-step Euler flow over a 50x7 EE-delta chunk. Guide on the clean
  estimate with a Cartesian cost (actions are EE deltas, so there is no FK needed for end-effector costs;
  integrate the deltas). Gradients flow through the about 300M action expert only, with a cached prefix
  KV. In PyTorch (LeRobot `pi05` or openpi-pytorch) this is a patch of `sample_actions`. X-VLA and GR00T
  have the same structure, and Cosmos Policy is guided through its action-latent denoising.
- **Held-out constraint shifts:** LIBERO-PRO position offsets at 3-4 levels, LIBERO-Plus layout
  (distractors) at levels 1-5, and our BDDL obstacles (a box in the reach path at k heights). The
  constraint families used for tuning must be disjoint from the ones used for testing.
- **Fine-tuning and retention on one 3090:**
  - pi0.5 LoRA (openpi JAX, measured 17.8 GiB at batch 16) or LeRobot PEFT (to measure). X-VLA full or
    LoRA, and SmolVLA full (6 GB).
  - Retention is measured on the 40 standard LIBERO tasks, which is cheap and standard.
  - Steerability after fine-tuning: re-run the same guided sampler on the fine-tuned weights.
  - Fine-tuning data: scripted or replayed demos in edited BDDL scenes, or the LIBERO-Plus training set.
- **Risks:**
  - Ceiling and memorization: clean is about 97%. That is fine for a shift study, but LIBERO-PRO shows
    task-level memorization, so effects may be "unlock a memorized trajectory" rather than steering.
  - Instruction-blindness of fine-tuned pi0.5 (our BEHAVIOR finding) may recur and must be checked.
  - VRAM: pi0.5 is 8 GB or more, plus guidance activations (est. 10-12 GB). GR00T needs 16 GB or more,
    so it runs only when the GPU is free.
  - LoRA throughput: about 2.4 samples/s, so short fine-tunes only (5-10k steps at batch 16).
  - Library pins: LeRobot latest vs our lerobot 0.5.2 / 0.4.3 envs. Use a separate venv under
    /home/behavior/ext.
- **First experiment (<1 day):** install LeRobot `[libero,pi]` in a new venv and run
  `lerobot/pi05_libero_finetuned` with `--policy.n_action_steps=10`, `MUJOCO_GL=egl` and `--seed` fixed.
  - Clean: LIBERO-Spatial plus LIBERO-Goal, 10 tasks x 20 initial states each, 400 episodes.
  - Shifted: one shift for 2 Goal tasks, either LIBERO-PRO position at 2 offsets or one BDDL box
    obstacle, with 20 paired initial states per condition.
  - Log VRAM, chunk latency, success with Wilson CIs, and per-episode traces.
  - Same day, if time allows: `lerobot/xvla-libero` on the same 400 clean episodes, as an architecture
    sanity point.

**2. RoboTwin 2.0 (SAPIEN, bimanual) with X-VLA-RoboTwin2 as the fine-tunable policy and Fast-WAM / Motus as
steering-only WAM arms.**
- **Why:**
  - A different simulator, a different embodiment (bimanual), and a **native clutter dial** (Easy vs Hard,
    distractors from an object library, configurable per item).
  - A built-in scripted demo generator for the fine-tuning arm, like ToyBlocks vecgen.
  - The largest set of open WAM checkpoints on one benchmark (Fast-WAM, LingBot-VA, Motus), with
    published per-axis numbers (2603.22078).
  - It tests whether "steer vs fine-tune" conclusions change for a policy with weaker clutter robustness
    (X-VLA layout 34.8 vs clean 65.6). That leaves a large gap to close, which is good for measuring
    steering.
- **Sampler guidance:** X-VLA uses 10-step flow, so guidance is easy in PyTorch. Fast-WAM (Wan DiT,
  about 110 ms per chunk on a 4090) can be guided on its action stream. LingBot-VA is too slow (5.2 s per
  chunk) to sweep.
- **Held-out constraint shifts:** clutter density and distractor class (train on some object categories,
  test on others); table height; obstacle cuboids inserted via the task config.
- **Fine-tuning and retention:** X-VLA 0.9B fits (est.). Retention is measured on the clean Easy split
  of the trained tasks. WAMs cannot be fine-tuned here.
- **Risks:**
  - Bimanual EE action space is a new codebase to learn.
  - RoboTwin's eval wrapper for some WAMs expects 4-8 GPUs (Fast-WAM fork note).
  - Fast-WAM VRAM is unknown (6B; est. 14-18 GB, so it needs the GPU to itself).
  - X-VLA clean success is only 66% on the robustness-study protocol.
  - The leaderboard renders in JS, so its rows are unverified.
- **First experiment (<1 day):** install RoboTwin 2.0 plus the X-VLA client. Pick 4 tasks where X-VLA's
  clean success is 50-90%, then run Easy vs Hard with 20 paired seeds each (160 episodes). Measure
  per-episode wall-clock and VRAM. If time is left, run Fast-WAM `robotwin_uncond_3cam_384` on one task
  to check memory and speed only.

**3. PolaRiS (Isaac Lab, DROID real-to-sim) with the `pi05_droid_jointpos_polaris` / pi0 / pi0-FAST
checkpoints.**
- **Why:**
  - A real-world-trained generalist rather than a benchmark-fine-tuned specialist, which matters for a
    "last-mile deployment" claim.
  - The **same family ships flow (pi0, pi0.5) and autoregressive (pi0-FAST) heads**, a clean control for
    "guidance needs a continuous head; prompt and goal steering does not".
  - Tested by the authors on an RTX 3090 (server plus sim). MIT licence.
  - New environments take about 1 h (phone video to splat plus mesh), and we can add obstacle meshes.
- **Sampler guidance:** pi0.5 10-step flow (as in option 1). Joint-position actions need FK for Cartesian
  costs (DROID Franka, so cuRobo FK from the ToyBlocks work transfers).
- **Held-out constraint shifts:** obstacle meshes added in the composition GUI. New objects need no new
  demos for evaluation.
- **Fine-tuning and retention:**
  - pi0.5-DROID LoRA fits (our measurement).
  - Fine-tuning data needs teleop or scripted sim demos; PolaRiS co-training used a small sim demo set.
  - Retention is measured on the other PolaRiS environments, which proxy for the real world (r about 0.9).
- **Risks:**
  - `num_envs=1` and splat rendering, so it is slow.
  - No published absolute success rates (figures only), so the baseline is unknown until we run it.
  - Static splat backgrounds mean added meshes look inconsistent with the scene.
  - A different Isaac Lab version from ToyBlocks, so it needs a separate venv.
  - JAX/openpi memory contention with Isaac.
- **First experiment (<1 day):** serve `pi05_droid_jointpos_polaris` with
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.45`, then run BlockStackKitchen and FoodBussing at 20 episodes each.
  Record progress, success, wall-clock per episode and VRAM. Repeat with the pi0-FAST checkpoint on the
  same seeds, for the AR-vs-flow baseline.

**Not ranked:**
- GR00T N1.7: steering-only on 24 GB. Use it inside option 1 as a panel member.
- Cosmos Policy: steering-only. Panel member in option 1.
- ManiSkill3: no strong base policy.
- SimplerEnv: obstacles are awkward.
- DreamZero, LingBot-VA, Verne: too large or slow.
- CyberWAM: weights not yet out, and too large next to OmniGibson.

### 4. Recommendation
Use **LIBERO + pi0.5 as the second platform**, with X-VLA (and Cosmos Policy for a WAM data point) on the
same harness as the architecture axis. Bring in **RoboTwin 2.0** if we want a second simulator, embodiment
and clutter dial for the generality claim. Keep **PolaRiS** for a final "real-world generalist" check and
the AR-vs-flow control. The cross-platform claim then has the form: steering's success-recovery vs
fine-tuning's success-recovery-minus-retention-loss, as a function of shift magnitude, measured on
ManiFlow-TB (consistency flow, joint space), pi0.5 (VLM + flow expert, EE deltas) and X-VLA (flow
Transformer).

### Sources (accessed 2026-12-12)
- openpi: https://github.com/Physical-Intelligence/openpi · LeRobot pi0.5: https://huggingface.co/docs/lerobot/en/pi05 ·
  LeRobot LIBERO: https://huggingface.co/docs/lerobot/en/libero · LeRobot PEFT: https://huggingface.co/docs/lerobot/peft_training
- PolaRiS: https://github.com/arhanjain/polaris · https://arxiv.org/abs/2512.16881 · sim-evals: https://github.com/arhanjain/sim-evals
- WAM robustness study (LIBERO-Plus / RoboTwin-Plus tables, latencies): https://arxiv.org/abs/2603.22078
- CyberWAM: https://github.com/xiaomi-research/cyberwam · Fast-WAM: https://github.com/yuantianyuan01/FastWAM ·
  LingBot-VA: https://github.com/robbyant/lingbot-va · Cosmos Policy: https://github.com/NVlabs/cosmos-policy ·
  OpenWAM: https://openwam.stanford.edu/ · DreamZero: https://github.com/dreamzero0/dreamzero · Awesome-WAM: https://github.com/OpenMOSS/Awesome-WAM
- GR00T: https://github.com/NVIDIA/Isaac-GR00T (LIBERO README under examples/LIBERO)
- X-VLA: https://huggingface.co/docs/lerobot/en/xvla · https://arxiv.org/abs/2510.10274 · https://huggingface.co/2toINF/X-VLA-RoboTwin2
- SmolVLA: https://arxiv.org/abs/2506.01844 · RDT: https://github.com/thu-ml/RoboticsDiffusionTransformer
- LIBERO-Plus: https://github.com/sylvestf/LIBERO-plus · LIBERO-PRO: https://github.com/Zxy-MLlab/LIBERO-PRO
- RoboTwin 2.0: https://github.com/RoboTwin-Platform/RoboTwin · https://arxiv.org/abs/2506.18088 · leaderboard https://robotwin-platform.github.io/leaderboard
