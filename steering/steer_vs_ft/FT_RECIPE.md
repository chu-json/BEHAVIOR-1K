# Specialist fine-tune recipe: ManiFlow-TB on perturbed ToyBlocks scenes

Status: research notes, 2026-12-11. Nothing here has been run yet (no GPU was used to write it). The
line numbers below are from reading the code at ToyBlocks `6fcb877` with maniflow-tb pinned at `c04eab7`.
Anything marked **UNVERIFIED** comes from reasoning, not from the code or a run.

Paths: `TB=/home/behavior/ext/toyblocks`, `REPO=$TB/repo`, `PY=$REPO/.venv/bin/python`,
`VAL=$TB/data/toyblocks-data/Easy/Val/Easy_Val_1k`, `H=/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/tb`.
Run everything from `$REPO`.

## 0. Pipeline at a glance

```
steer_queue.py (perturbed setups) -> evaluate.py, zero actions, short episodes, --tamper_output_dir
   -> TAMPER dir (env package + reset_states.pkl + problems.json, one entry per perturbed scene)
   -> vecgen run.py --init-from-scene (FF + cuRobo expert)  [+ --record-videos, or render.py afterwards]
   -> annotate_target_xy.py (goal.action / goal.position) -> merge_datasets.py
   -> overwrite meta/stats.json with the released stats.json   <-- REQUIRED, see Pitfalls 1
   -> train_maniflow.py --pretrained_checkpoint ... (flags that reproduce the released config)
```

## 1. Expert data from the perturbed scenes

### What the expert is
- vecgen: `scripts/vecgen/run.py`. One Isaac process runs FF planning for each env, batched skills
  (Pick/Place/Flip/Rotate) on a pool of cuRobo IK and trajopt solvers, a check of every skill's effect
  against the sim, and LeRobot recording (docstring at `scripts/vecgen/run.py:1-15`; imports at `:50-79`).
- **It can start from a given scene.** `--init-from-scene` (`scripts/vecgen/run.py:115-121`) plans each
  episode from the live reset state (`on` / `on_table` / `clear` / `ori_of` read off the scene) instead of
  from the PDDL `:init`. The help text names TAMPER's captured states as the use case. `--reset-state-ids`
  (`:178-183`) runs only the listed states, once each. If `--env-path` holds a `problems.json`,
  `--pddl` is not needed (`:359-387`). The init-from-scene branch is at `:454`.
- Inputs it needs: an **env package directory** that holds `env.py`/`env_cfg.py`/`__init__.py`, a
  `reset_states.pkl` of sim state dicts (from `base_env.get_state_dict(..., is_relative=True)`), and a
  `problems.json` that gives each state its goal problem and blocks.

### Can our perturbed setups be fed in directly?
Not directly. `steer_queue.perturb()` returns queue *setup* dicts (`objects` poses,
`high_level_state`, `pddl_goal`, ...), but vecgen reads *sim state dicts* from `reset_states.pkl`.
The supported bridge is TAMPER capture:
- `scripts/evaluate.py --tamper_output_dir DIR` (`src/toyblocks/eval/args.py:458-484`) installs
  `TamperCollector` (`src/toyblocks/eval/run_eval.py:1425-1436`). At each auto-reset it snapshots the
  ending episode's sim state (`src/toyblocks/eval/tamper.py:257-319`, `get_state_dict(...,
  is_relative=True)` at `:278`). It zeroes velocities and aligns the PD targets (`_quiesce_state`, `:96`)
  but leaves object poses exactly as they were.
- It writes a vecgen env package: a clone of the eval's autogen package, `reset_states.pkl`, and a
  `problems.json` / `problems/*.pddl`. For dataset queues, each problem is rebuilt from the setup's
  `pddl_goal`, with `:objects` = the setup's blocks (so our moved distractors are included) and `:init` =
  `high_level_state`, which `--init-from-scene` ignores anyway (`tamper.py:357-393`; `docs/tamper.md`
  "Where a state's goal comes from").
- Capture takes the **terminal** state, not the initial one. To capture the perturbed initial scene,
  run the eval with **zero actions** (no `--policy_host` and no `--random_actions`, so
  `run_eval.py:1135` returns `torch.zeros`) and **short episodes**.
  - Leave the env's default control mode in place, `arm_relative_joint_gripper_binary`
    (`src/toyblocks/tasks/base_env_cfg.py:48`). With relative joints, zero actions mean "hold". Do NOT
    pass `--control_mode arm_joint_gripper_binary` as the eval pipeline does
    (`scripts/eval/run_eval_pipeline.sh:404`): with absolute control, zeros would drive the arm to q=0.
  - A gripper action of 0 means open (isaaclab `binary_joint_actions.py:140-142`: `actions < 0` closes).
- `steer_queue.py` already serves the official queue API (it subclasses `serve_episode_queue`), so it
  can be the queue for this capture eval.

### Commands (UNVERIFIED end to end; each step follows the documented TAMPER flow in `docs/tamper.md`)
Keep training scenes separate from evaluation scenes. The day-1 and day-2 evals use Val episodes 0-119
(`tb/queue_day2.sh`), so draw specialist scenes from Val 200-999, or from `Easy_Test_1k`. Run one
capture per perturbation family. Use a different `--perturb-seed` from the eval's default of 0.

```bash
cd $REPO; export OMNI_KIT_ACCEPT_EULA=YES PATH=$REPO/.venv/bin:$PATH
# (a) eval env package for the source episodes (writes src/toyblocks/tasks/autogen/tbspec_src, as the eval pipeline does)
python scripts/generate_task_from_dataset.py --dataset-path $VAL --domain-path src/toyblocks/tamp/blocks \
    --output-dir src/toyblocks/tasks/autogen --task-name tbspec_src --episode-indices 200-999 --headless
# (b) perturbed queue
python $H/steer_queue.py --dataset-path $VAL --episode-indices 200-999 --perturb tower:2 \
    --perturb-seed 1 --port 8011 &
# (c) capture the perturbed initial scenes: zero actions, 2 s episodes (blocks settle; timeout -> captured)
python scripts/evaluate.py --task tbspec_src-v0 --queue_url http://localhost:8011/next \
    --obs_mode rgb --enable_cameras --num_envs 8 --env-cfg.episode-length-s 2.0 \
    --tamper_output_dir $TB/spec/tower2/tamper --output_dir $TB/spec/tower2/capture_eval --headless
# (d) expert demos from every captured scene (FF from the scene + cuRobo), with cameras recorded
python scripts/datagen/run_tamper_pipeline.py --tamper-dir $TB/spec/tower2/tamper \
    --exec-num-envs 16 --record-videos --skip-merge \
    --data-dir $TB/spec/tower2/datasets
#   = per problem dir: python scripts/vecgen/run.py --env-path <tamper>/unknown_problem \
#       --domain src/toyblocks/tamp/blocks/domain.pddl --init-from-scene --reset-state-ids <ids> \
#       --episodes N --num-envs 16 --seed 0 --record <data>/problem_unknown_problem --mark-complete \
#       --headless --record-videos --enable_cameras          (run_tamper_pipeline.py:175-196)
```
Notes:
- Do not pass `--dataset_path` to the capture eval. The TAMPER doc warns that it turns on the
  abs-mode PD settle. Use `--obs_mode rgb --enable_cameras`, because `state` crashes on autogen envs
  (`docs/tamper.md` Troubleshooting).
- If episodes never end, nothing is captured (`episode_length_s` defaults to 99999). Keep
  `--expert_timeout_scale` at 0, its default.
- To get several demos from the same scene, re-run step (d) with a different `--seed`. vecgen physics
  and planning are not bit-deterministic, so the trajectories differ.
- Expect some scenes to fail. cuRobo may report `INVALID_START_STATE_WORLD_COLLISION`, the 5 mm
  `adjacent` gap may defeat the scripted grasp, or a tower may topple during the 2 s settle. Only
  `blocks_success` episodes are merged (`merge.md`), and the success rate per family is a result to
  report in its own right.
- **ontop:** FF must unstack the blocker first. The goal is unchanged, but `clear(target)` is false in
  the scene that `--init-from-scene` reads. Commit 9a576fb found movable ontop 30/30 FF-feasible. Use
  `--permission movable` for the specialist data. Under `protected` the blocker is hidden from the
  planner and FF finds no plan.

### Alternatives considered
- Write `reset_states.pkl` by hand from the setups. This is possible but undocumented: it needs the
  exact `get_state_dict` layout plus scene-profile ids. Not recommended.
- Use task-gen + `run_datagen_pipeline.py --num-distractors`. This samples *new* random scenes, not our
  three controlled perturbation families, so it is a weaker "specialist".

## 2. Rendering into a LeRobot dataset ManiFlow can train on

ManiFlow (released config) reads `observation.images.camera:front_camera` and
`observation.images.camera:gripper_camera` (native 640x360, `use_rgb_224: false`), plus `goal.action`
(language), `goal.position` (target heatmap), `action.joint_target` + `action.gripper_position`,
`action.low_level_action` (needed by `pause_on_attempt`) and `observation.state.joint_position`.

There are two ways to get the pixels.
- **A. `--record-videos --enable_cameras` during vecgen** (used in the commands above). Cameras come
  from the env package's own scene, i.e. the same look as the eval scene. This also records
  `observation.camera_pose/intrinsics`, which annotation needs. Simplest; matches the eval look
  (UNVERIFIED that it is pixel-identical; `Easy_Val_1k/meta/recording_config.json` says the Val set was
  itself recorded with `record_videos: true`).
- **B. A separate render stage** (`docs/.../datagen/render.md`): this adds domain randomization if we
  want the training-style look. The pipeline-equivalent manual command, with the pipeline defaults from
  `render.md` "Through the pipeline" and `local.md:182-185`:
  ```bash
  python scripts/render/run_local_render.py -- python scripts/render/render.py $TB/spec/tower2/datasets \
      --env_file $TB/spec/tower2/tamper/unknown_problem/env.py --output $TB/spec/tower2/render/job_plain \
      --flags src/toyblocks/domain_randomization/flags/render_flags_plain.yaml \
      --skip_cameras left_camera --skip_failure_episodes --extra_rgb 224 --extra_depth rg8_55_224 \
      --extra_rgb_GOP 2 --rgb_GOP 2 --env_spacing 60 --camera_base scene --rtx_warmup_frames 16 --num_envs 8
  python scripts/render/validate_dataset_videos.py $TB/spec/tower2/render/job_plain --frames
  ```
  `run_local_render.py` is required because `render.py` hangs in teardown. `--camera_base scene` is
  required because vecgen records no camera pose. For the training look, use
  `render_flags_allrand_texcache_glyphs_trainsplit_symmetric.yaml`, which needs the HDRI pools
  (`local.md` "HDRI backdrops"). B cannot be combined with A.

Then annotate and merge:
```bash
python src/toyblocks/data_annotation/annotate_target_xy.py $TB/spec/tower2/datasets/problem_unknown_problem -j 8
python scripts/datagen/merge_datasets.py --input_dirs $TB/spec/tower2/datasets \
    --output_dir $TB/spec/merged/tower2 --cameras all --num_workers 8
```
- Annotation refuses to run without the front `camera_pose` + `intrinsics` columns. It can also exit 0
  and still write empty strings or NaN positions, so check a parquet afterwards (`annotate.md`
  "Common pitfalls"). It rewrites parquets in place and is not atomic, so keep a copy.
- Merge collects only `problem_*/blocks_success`. Always pass `--cameras all`.
- The loader assumes **one video file per episode**, at `videos/<cam>/chunk-{ep//1000:03d}/file-{ep%1000:03d}.mp4`
  (`maniflow-tb/hvla/dataloader/franka_dataset.py:1697-1704`). The ToyBlocks recorder and merge produce
  that layout (HF `Easy_Train` has 31,942 video files per camera for 31,942 episodes). A stock LeRobot
  v3 aggregated dataset, with several episodes per mp4, would decode the wrong frames silently.
- The loader insists on native 16:9 frames (`_assert_native_16_9`, `franka_dataset.py:72`).

## 3. Fine-tuning ManiFlow-TB

### Entry points
- Launcher: `maniflow-tb/scripts/train_maniflow.py`. It builds `accelerate launch --config_file
  hvla/config/deepseeds/deepspeed_zero2.yaml ... hvla/training/train_hvla.py --config_yaml
  ./examples/Franka/train_maniflow_multimodal.yaml <dotlist overrides>` and runs it inside `maniflow-tb/`
  (`train_maniflow.py:540-605,795-818`). `--dry_run` prints the command. Every flag is documented in
  `docs/source/user_guide/workflows/imitation_learning/train_maniflow.md`.
- Loading from the released checkpoint: `--pretrained_checkpoint <file>` (`train_maniflow.py:117,618-620`)
  becomes `trainer.pretrained_checkpoint` and is loaded by `load_pretrained_backbones`
  (`train_hvla.py:646-650`). It is a full `load_state_dict(strict=True)`
  (`trainer_utils/trainer_tools.py:255-262`), so any architecture mismatch fails loudly. Optimizer,
  scheduler, EMA and step all start fresh. Do not use `--resume`: it needs a run directory with a
  sharded optimizer state.
- Checkpoint contents: 489 bf16 tensors, about 322M params. That splits into DiT blocks 177M, CLIP
  ViT-B/16 86M and T5-small 52M (frozen: `ditx.py:474-478`). About 270M are trainable.

### Flags that reproduce the released architecture and data semantics
Compare `$TB/models/maniflow-tb/config.yaml` with the launcher defaults. The defaults already match
horizon 50, n_action_steps 25, abs actions, front+gripper RGB, CLIP ViT-B/16, token heatmap via
`shared_rgb` (sigma 0.8, mask 0.1), T5-small `action_only` as `token`, `depth_encoder shared_rgb`
(which sets `ptmap_encoder_type shared_rgb` and `ptmap_backbone`= the RGB backbone), and state_dim 9.
With `--camera_config` unset (`cc=None`, `train_maniflow.py:398`), the template's
`front_depth`/`camera_intrinsics` shapes stay as in the release. You **must add**:
`--pause_on_attempt --filter_joint_jumps 0.5 --filter_small_rotates 10 --drop_redundant_table_moves`.
The release was trained with these (`config.yaml` `datasets.vla_data`). Without `--pause_on_attempt`,
action dim 9 means pd_mode instead of the play mode, and the server feeds the play mode back.
`--data_mix` is ignored for `franka_multimodal` (only used by the YAM loaders, `hvla/dataloader/__init__.py:75`).

### Command (single 3090, shared GPU)
```bash
cd $REPO
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline HF_HUB_OFFLINE=1 $PY maniflow-tb/scripts/train_maniflow.py \
  --num_gpus_per_node 1 --run_root_dir $TB/runs_ft --user_prefix spec_tower2 \
  --data_root_dir $TB/spec/merged/tower2 $TB/spec/merged/retention \
  --dataset_ratio 1,1 \
  --pretrained_checkpoint $TB/models/maniflow-tb/checkpoints/steps_200000_model.safetensors \
  --pause_on_attempt --filter_joint_jumps 0.5 --filter_small_rotates 10 --drop_redundant_table_moves \
  --duration 10000 --save_interval 2000 --logging_frequency 50 --dbs 32 --num_workers 6 --dry_run
```
- **Learning rate / warmup are not launcher flags.** The template fixes lr 1e-4, warmup 500 and a
  cosine schedule over `--duration` (`examples/Franka/train_maniflow_multimodal.yaml`, trainer
  section). `train_hvla.py` accepts any dotlist override (`train_hvla.py:1387-1408`), but the launcher
  uses `parse_args` (`train_maniflow.py:293`) and does not forward unknown flags. Take the `--dry_run`
  command and append, for example, `--trainer.learning_rate.base 3e-5 --trainer.num_warmup_steps 200`
  before running it. The values are a suggestion for fine-tuning (UNVERIFIED); the release used 1e-4.
- `trainer.freeze_modules` (comma-separated module paths, `trainer_tools.py:67-80,150-175`) and
  `--freeze_rgb_backbone` can cut memory and forgetting. They are optional and untested here.
- Outputs: `$TB/runs_ft/<run_id>/{config.yaml,stats.json,checkpoints/steps_N_model.safetensors}`.
  Serving uses those (online weights, not EMA). Evaluate with `launch_eval.py --policy maniflow
  --model-path <run>/checkpoints/steps_N_model.safetensors`; config and stats are found next to it
  (`maniflow_serving_utils.py:1000-1010,1194-1210`). `tb/run_eval.sh` hard-codes the released model
  path, so give it a `MODEL_PATH` override before evaluating the specialist.

### Memory and precision on a 24 GB 3090
- bf16 mixed precision is always on: `Accelerator(deepspeed_plugin=..., mixed_precision="bf16")`
  (`train_hvla.py:70-78`). There is no flag for it.
- `enable_gradient_checkpointing` is in the config but **no code reads it** (grep of `hvla/`). It does
  nothing.
- **`--grad_accum` does nothing on the default AdamW/DeepSpeed path.** `build_accelerator` hard-codes
  `DeepSpeedPlugin(gradient_accumulation_steps=1)` (`train_hvla.py:70-77`). Accelerate then prints
  "mismatch ... Using DeepSpeed's value" and uses 1 (`accelerate/accelerator.py:2177-2184`, v1.16.0).
  `accelerate launch` with the ZeRO-2 YAML also resets `ACCELERATE_GRADIENT_ACCUMULATION_STEPS` to the
  YAML's 1 (`accelerate/utils/launch.py:529-530`). Accumulation works only with `--optimizer muon`
  (DDP path, `train_hvla.py:56-67`), which also changes the optimizer and confounds the comparison.
  For real accumulation with AdamW, use a 6-line wrapper in `tb/`. It is UNVERIFIED; run it via
  `accelerate launch` in place of `hvla/training/train_hvla.py`:
  ```python
  import os, runpy, sys, accelerate
  _P = accelerate.DeepSpeedPlugin
  def _plugin(*a, **kw):
      kw["gradient_accumulation_steps"] = int(os.environ.get("TB_GRAD_ACCUM", "1")); return _P(*a, **kw)
  accelerate.DeepSpeedPlugin = _plugin          # train_hvla does `from accelerate import DeepSpeedPlugin`
  sys.argv[0] = "hvla/training/train_hvla.py"; runpy.run_path(sys.argv[0], run_name="__main__")
  ```
  `completed_steps` counts optimizer steps only (`train_hvla.py:1052-1055`), so `--duration` stays in
  optimizer steps.
- Rough budget (UNVERIFIED): AdamW states + fp32 master copy for about 270M trainable params is about
  4-5 GB, and activations scale with `--dbs`. Start with `--dbs 16` or `32` and a 20-step probe
  (`--duration 20 --save_interval 20`), and read `nvidia-smi`. The machine has 12 CPUs and 31 GB RAM,
  so use `--num_workers 4-6`, not the default 12 (each worker decodes video with TorchCodec).
- **Last-batch crash:** if `N mod dbs` is 1-3, the consistency sub-batch is empty and T5 raises
  `IndexError` (`imitation_learning.md` "The last batch of an epoch"). Read `train: <eps> episodes, <N>
  samples` in the log and pick a `--dbs` for which that does not happen.
- Throughput is not documented anywhere. Estimate (UNVERIFIED): about 70 GFLOP forward per sample (3
  ViT-B/16 passes for front, gripper and heatmap, plus the DiT), so about 50-100 samples/s on a 3090 at
  realistic MFU, which is about 2-3 it/s at dbs 32. Measure it with the 20-step probe (tqdm it/s and
  `data_wait`).

## 4. Mixture / retention

- Co-training is built in. Pass several `--data_root_dir`. `--dataset_ratio a,b` **subsamples** the
  larger dataset's episodes to the ratio; it does not oversample (`franka_dataset.py:1510-1532`).
  `--max_episodes n1,n2` caps each root, with a seed-42 shuffle (`:1489-1508`). Validation is held out
  per root (`val_ratio` 0.05).
- **Original training data:** HF `allenai/toyblocks-data` has only `Easy/Train/Easy_Train` and
  `Easy/Test/Easy_Test_1k` (checked with the HF API; there is no Val on HF). `Easy_Train` has 31,942
  episodes and 27.6M frames, **1.71 TB** in total: parquet 41.5 GB, native front RGB 244 GB, native
  gripper RGB 190 GB, 224 sidecars 95+73 GB, the rest is depth. It is **not** the full mixture behind
  the release. The release's stats count 57.1M frames from "three datasets" (model card), and its
  joint q01/q99 range is much wider than `Easy_Train`'s (e.g. joint 1 q01 -2.06 vs -1.26). The other
  two datasets are not on HF; the README links a GCS bucket `toyblocks-data` (UNVERIFIED contents).
  272 GB is free on this disk, so the full native-RGB `Easy_Train` (~476 GB) does not fit and is far
  over the 50 GB guideline.
- Partial `Easy_Train` download (UNVERIFIED but structurally plausible): the loader enumerates episodes
  from whatever `data/**/*.parquet` exist (`data_loading_utils.py:76-81`). It never reads
  `meta/episodes` and finds videos by episode index. Downloading `meta/{info,stats}.json`, K parquet
  files and only those episodes' two native RGB videos (~13.6 MB/episode) costs about 30 GB for ~2k
  episodes.
- Recommended retention set: run the **same capture + expert pipeline with `--perturb none`** on
  disjoint Val/Test episodes. It has the same look, labels and recorder and needs no download. A 1:1
  ratio of perturbed to clean demos is a reasonable first point. Report retention as clean-scene
  success, paired on the same episodes as `gateA_official`.

## 5. Pitfalls

1. **Normalization stats: reuse the released ones; do not recompute.** The dataset reads
   `<root>/meta/stats.json` and merges roots by min(q01)/max(q99) (`franka_dataset.py:906-923`).
   It normalizes actions with `action.joint_target` q01/q99 in abs mode (`:1055-1057,1297-1300`) and
   state with `observation.state.joint_position` (`:1309-1311`). Training then saves the merged stats
   as the run's `stats.json`, and serving uses that (`train_hvla.py:178-186`). A new perturbed dataset
   has much narrower ranges than the release (Val action.joint_target q01 `[-1.12,-0.79,-0.74,...]`
   vs released `[-2.06,-1.24,-1.66,...]`). Fine-tuning on it as-is would rescale every
   action/state dimension under the pretrained weights. **Before training, copy
   `$TB/models/maniflow-tb/stats.json` over `meta/stats.json` of every root** (it has all 97 keys,
   including joint_velocity, ee_position and wrench, which the loader also reads, `:1313-1328`). Then
   diff the run's `stats.json` against the released one. Leave `--action_norm_band` at `q01_q99`.
2. **T5 text encoder:** frozen and not fine-tuned. It loads `google-t5/t5-small` from the HF cache
   (`ditx.py:424-478`); it is cached in `~/.cache/huggingface/hub`, so `HF_HUB_OFFLINE=1` works.
   Language is `goal.action` text with coordinates stripped (`action_only`). A new phrasing in the
   expert's labels (e.g. a relocate step for the ontop blocker) would be out of vocabulary for the
   DiT's language adaptor. Check the `goal.action` value counts against `Easy_Val_1k`.
3. **Heatmap token:** the target heatmap is built from `goal.position` (front-camera pixels) with
   sigma 0.8 patches (`franka_dataset.py:1737-1752`). Without annotation, or with NaNs, every sample
   becomes "no target", which matches the 10% target-mask dropout, so the model silently trains
   target-free. At eval time the oracle HL provides the target, so the specialist's targets for
   inserted steps (moving the blocker) must match what our oracle emits for the same step.
4. **Play mode:** the release has `pause_on_attempt: true`. The 9th action dimension is the play mode
   (1 play, 0 pause, -1 skill done), derived from `action.low_level_action` switch frames
   (`franka_dataset.py:798-815,1536-1551`). Omitting `--pause_on_attempt` changes the label meaning
   while still loading strict.
5. `strict=True` loading catches shape mismatches only, not semantic ones (`language_mode`,
   `pause_on_attempt`, filters). After a 20-step smoke run, `diff` the run's `config.yaml` against
   `$TB/models/maniflow-tb/config.yaml`.
6. The capture eval must use relative control (zero actions = hold). Never use the pipeline's absolute
   `--control_mode` for it.
7. GPU etiquette: datagen, Isaac and training all use the 3090. Use the `GPU_LOCK` convention from
   `tb/queue_day2.sh`, and do not overlap with eval queues or MedGemma.

## 6. Open questions

- Does the vecgen expert actually solve each family? Tower: is the distractor tower in the cuRobo
  collision world during transport (expected, per "separate collision world per environment", but
  UNVERIFIED)? Adjacent at 5 mm: does the scripted grasp fit, and do derived facts (`pick_obstructs`
  etc., not disabled unless `--no-derived`) make FF relocate the neighbour? Run a 16-scene pilot per
  family and log the success rate.
- Is the look recorded with `--record-videos` the same as the eval scene's look? Compare a frame
  against an eval sensor-obs video.
- Does a zero-action 2 s settle change the perturbed poses (tower wobble)? Compare captured poses
  against `perturb.moved`.
- Should the eval for the specialist arm stay on Val 0-119 with the specialist trained on Val 200-999?
  The scenes share a distribution but no episodes. That fits "last-mile deployment", but say it in the
  write-up.
- Fine-tuning learning rate, number of steps and freezing: fix one budget (e.g. 10k steps, effective
  batch 64) to compare against steering compute.

## 7. Estimated compute (all UNVERIFIED)

| Step | Estimate |
|---|---|
| Capture eval (zero actions, 2 s episodes, 800 setups, 8 envs) | Isaac start ~3-5 min + ~1 min per 100 setups |
| Expert execution | TAMPER example: 16 states in ~72 s on a 5090 with 8 envs, no video (`docs/tamper.md` worked example). Val episodes average ~811 frames (32 s); ontop adds a pick-and-place. With `--record-videos` on a shared 3090, guess ~0.5-1 h per 500 demos |
| Disk | parquet ~1.2 MB/episode (Val: 1.2 GB / 1k); recorded videos with depth ~30-50 MB/episode, so 1k demos ≈ 30-50 GB. Drop depth/left camera if possible (`--skip_cameras left_camera --skip_depth` in render mode B) |
| Fine-tune | 10k steps x dbs 32 = 320k samples ≈ 1-2 h at 50-100 samples/s; 20k steps ≈ 2-4 h. One run per family + mixture arm → about one GPU-day for the arm, including evals |
