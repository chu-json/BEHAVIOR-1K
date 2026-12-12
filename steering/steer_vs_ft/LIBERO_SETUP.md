# LIBERO + pi05_libero (openpi, PyTorch path): setup notes

Prepared 2026-12-12, CPU only. The GPU was not touched: another queue holds `/home/behavior/ext/GPU_LOCK`. This is
the second platform from `PLATFORMS.md` §2. Nothing in the `behavior` env, `openpi-comet`, `toyblocks` or the system was
modified.

## 1. What is installed where (total about 32 GB, all under `/home/behavior/ext/libero_pi05/`)

| Path | Size | What |
|---|---|---|
| `openpi/` | 0.9 GB source | Fresh clone of Physical-Intelligence/openpi @ `215abfb` with submodules (`third_party/libero` @ `f78abd6`, `third_party/aloha`) |
| `openpi/.venv` | 7.9 GB | Policy env (uv, Python 3.11): torch 2.7.1+cu126, jax 0.5.3 (cuda12), transformers 4.53.2 **with openpi's `transformers_replace` patch applied** |
| `openpi/examples/libero/.venv` | 4.5 GB | LIBERO client env (uv, Python 3.8): robosuite 1.4.1, mujoco 3.2.3, torch 1.11+cu113, `libero` (editable, from the submodule), `openpi-client` |
| `checkpoints/pi05_libero/` | 12 GB | Original JAX/orbax checkpoint (`params/` + `assets/physical-intelligence/libero/norm_stats.json`). Downloaded anonymously over HTTPS from `storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/`, with sizes checked against the bucket listing |
| `checkpoints/pi05_libero_pytorch/` | 6.8 GB | PyTorch conversion: `model.safetensors` (bf16, 812 tensors, 7.23 GB), `config.json`, `assets/` |
| `libero_config/config.yaml` | – | LIBERO path config. Used through `LIBERO_CONFIG_PATH`, so `~/.libero` is never created |
| `scripts/` | – | Helper scripts (listed below) |
| `perturbed_bddl/` | – | Generated obstacle variant(s) |
| `logs/` | – | Logs and check images (`cpu_check_agentview.png`, `obstacle_variant.png`, `libero_obs_spatial_t0.npz`) |

Isolation notes:
- Both venvs were built with `UV_LINK_MODE=copy`. The transformers patch therefore exists only in this venv and does
  **not** leak into the shared uv cache (the README warns about this happening with hardlink mode). The link count
  was checked: it is 1.
- **Never run `uv run` / `uv sync` in this `openpi/` without re-applying the patch.** A sync can reinstall
  transformers and silently undo it. Call `.venv/bin/python` directly. To re-apply:
  `cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`
- The PaliGemma tokenizer is read from the existing shared cache `~/.cache/openpi/big_vision/` (already there from
  Nov 2; nothing new was written). For full isolation, set `OPENPI_DATA_HOME=/home/behavior/ext/libero_pi05/openpi_cache`.

Scripts in `/home/behavior/ext/libero_pi05/scripts/`:
- `client_env.sh`: source this for the client (venv, LIBERO paths, headless EGL on CPU).
- `download_ckpt.sh`: resumable anonymous checkpoint download.
- `cpu_env_check.py`: LIBERO env smoke test.
- `cpu_policy_check.py`: openpi config, norm stats and transforms check (no weights).
- `convert_lowmem.py` + `ts_restore.py`: low-RAM JAX→PyTorch conversion.
- `save_libero_obs.py`, `cpu_pytorch_infer.py`: end-to-end PyTorch policy check on a real LIBERO observation.
- `serve_pi05_pytorch.py`: websocket server for the PyTorch checkpoint (bf16 build, compile off by default).
- `make_obstacle_variant.py`: perturbed-BDDL prototype.

## 2. Commands (for later, when the GPU is free)

**Policy server, PyTorch (preferred, since we will edit the loop):**
```bash
cd /home/behavior/ext/libero_pi05/openpi
.venv/bin/python ../scripts/serve_pi05_pytorch.py --device cuda:0 --port 8000      # --compile-mode max-autotune once the loop is frozen
```
The stock route also works: `.venv/bin/python scripts/serve_policy.py --port 8000 policy:checkpoint --policy.config=pi05_libero --policy.dir=/home/behavior/ext/libero_pi05/checkpoints/pi05_libero_pytorch`.
Two caveats with the stock route. (a) It builds the whole model in fp32 on the host first (about 15 GB of host RAM at
load). (b) The config default is `pytorch_compile_mode="max-autotune"`, so the first call is slow and compile can
fight edits to the loop. The wrapper avoids both.

**Policy server, JAX (reference / parity check):**
```bash
cd /home/behavior/ext/libero_pi05/openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 .venv/bin/python scripts/serve_policy.py --port 8000 policy:checkpoint \
    --policy.config=pi05_libero --policy.dir=/home/behavior/ext/libero_pi05/checkpoints/pi05_libero
```
By default JAX preallocates 75% of VRAM, so set the fraction (or `XLA_PYTHON_CLIENT_PREALLOCATE=false`) to share the GPU.

**LIBERO client (CPU sim, software rendering):**
```bash
cd /home/behavior/ext/libero_pi05/openpi && source ../scripts/client_env.sh
python examples/libero/main.py --args.task-suite-name libero_spatial --args.num-trials-per-task 20 \
    --args.port 8000 --args.video-out-path /home/behavior/ext/libero_pi05/runs/videos
```
`client_env.sh` sets: `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json MUJOCO_EGL_DEVICE_ID=1`.
This forces Mesa's software EGL device (llvmpipe), so rendering does not use the NVIDIA GPU. OSMesa is not installed
on the system, and the default EGL would pick the NVIDIA device. Mesa device 0 is the NVIDIA DRM node, which Mesa
cannot drive: `LIBGL_ALWAYS_SOFTWARE=1` segfaults on it. Once the GPU is free, NVIDIA EGL can be used for faster
rendering by dropping `__EGL_VENDOR_LIBRARY_FILENAMES` and `MUJOCO_EGL_DEVICE_ID`. On exit there is a harmless
`EGLError` in `MjRenderContext.__del__`.

## 3. Verified on CPU

1. **LIBERO env** (`cpu_env_check.py`): libero_spatial task 0 ("pick up the black bowl between the plate and the
   ramekin and place it on the plate").
   - Env build + reset took 10 s. `init_states` has shape (50, 92), i.e. the mujoco state of 50 fixed inits.
   - 20 zero-actions (`[0]*6+[-1]`) took 6.9 s, about 0.35 s/step at 256×256 with 2 cameras rendered in software.
   - Observation keys: `agentview_image` (256,256,3) uint8 and `robot0_eye_in_hand_image` (256,256,3) uint8. Both are
     stored upside down; main.py rotates them 180° and resize-pads them to 224. Also `robot0_eef_pos` (3),
     `robot0_eef_quat` (4), `robot0_gripper_qpos` (2), `robot0_joint_pos` (7), `robot0_proprio-state` (39),
     `object-state` (70), and `<obj>_pos/_quat/_to_robot0_eef_pos/_quat` for every object.
   - The rendered image is correct (`logs/cpu_check_agentview.png`).
2. **openpi config** (`cpu_policy_check.py`): `pi05_libero` = Pi0Config(pi05=True, action_dim=32, action_horizon=10,
   max_token_len=200, bf16, gemma_2b + gemma_300m expert).
   - Asset id `physical-intelligence/libero`, quantile normalization.
   - Transforms produce `state` (32), three 224×224 images (the right wrist is zero-padded and masked), and
     `tokenized_prompt` (200).
   - PI0Pytorch has 3.617 B params (meta-device count).
3. **Conversion done on CPU.** The stock `examples/convert_jax_model_to_pytorch.py` restores everything in fp32 and
   then builds an fp32 model, which needs about 25–30 GB of host RAM. That was not safe next to the running eval jobs.
   `scripts/convert_lowmem.py` reuses the stock slicing code unchanged, but:
   - reads orbax leaves one at a time via tensorstore and casts them to bf16;
   - builds the model on `meta` and attaches tensors with `assign=True`;
   - writes the safetensors file tensor by tensor.

   It took **27 s, peak RSS 10.7 GB**, and was run inside a `systemd-run --user --scope -p MemoryMax=14G` cap.
   Numerically it equals the stock default (`--precision bfloat16` casts the whole model to bf16 before saving), and
   the JAX inference path also restores all params as bf16. Two of my attempts were OOM-killed inside the cap without
   affecting anything else: orbax restores all leaves concurrently in fp32, peaking above 15 GB even with
   `restore_concurrent_gb=1`.

   Two small fixes over the stock script:
   - PaliGemma `lm_head` is re-tied to `embed_tokens`. The expert `lm_head` is not in the checkpoint and openpi never
     uses it; the stock script leaves it at random init, and I write zeros.
   - The stock script copies `<ckpt>/../assets`, which is the wrong level for this layout, so I copy `<ckpt>/assets`.
4. **End-to-end PyTorch policy on CPU** (`cpu_pytorch_infer.py`; real LIBERO observation from spatial task 0 after 10
   settle steps; two noise seeds):
   - Load took 91 s.
   - Inference took **116 s per chunk on CPU** (8 threads; bf16 on CPU is slow).
   - Output is (10, 7) actions: smooth, the gripper stays open (≈ −1.0), and the two seeds are consistent (for example,
     the x-delta ramps 0.07 → 0.93). That looks like a reach motion, but the closed loop was not checked.
   - Note: the projection heads (`action_in/out_proj`, `time_mlp_*`) must stay fp32, as in stock `load_pytorch`. The
     wrapper scripts handle this.
5. **Not checked yet** (needs GPU): PyTorch vs JAX parity on identical noise, and the closed-loop success rate
   (reported 98.8 / 98.2 / 98.0 / 92.4).

## 4. What still needs the GPU, and how much memory

- Inference: 7.2 GB of bf16 weights plus KV cache and activations, about **8–9 GB** (openpi says >8 GB). torch.compile
  adds a little workspace.
- Guided sampling (backprop through the 300M action expert for d cost/d x_t, with the prefix KV cache frozen): expect
  roughly **+1–3 GB** for activations. Keep the prefix pass under `torch.no_grad()`.
- Note: `Policy.infer` (PyTorch path) does **not** wrap sampling in `no_grad`, and params have `requires_grad=True`.
  For the guided variant, call `model.requires_grad_(False)` once and enable grad only on `x_t`.
- JAX server: same weights; limit preallocation (see §2).
- Speed reference: a 3090 should give roughly 50–100 ms per 10-step chunk without compile (to be measured).
  One rollout of 220–520 steps with replan every 5 steps means 44–104 policy calls.
- The client sim itself runs on CPU (0.35 s/step with software rendering, faster with NVIDIA EGL). Batched rollouts
  would need several client processes.

## 5. Where the denoising loop lives (for guidance + risk gate)

File: `/home/behavior/ext/libero_pi05/openpi/src/openpi/models_pytorch/pi0_pytorch.py`
- `PI0Pytorch.sample_actions(self, device, observation, noise=None, num_steps=10)`, **L377–420**:
  - L381–383: noise `(B, 10, 32)` from `sample_noise` (L173).
  - L385–400: prefix pass (images + language) that builds `past_key_values`. This runs once per chunk.
  - L402–406: `dt = -1/num_steps`, `time = 1.0`.
  - **L407 `while time >= -dt / 2:`**, then L409 `v_t = self.denoise_step(...)`, then **L418 `x_t = x_t + dt * v_t`**
    (Euler step), then L419 `time += dt`. L420 returns `x_t`.
- `PI0Pytorch.denoise_step(...)`, **L422–462**: suffix embedding of (x_t, t) through `embed_suffix` (L238; pi05 uses
  adaRMS time conditioning and **no state token**), then the expert forward against the cached prefix, then
  `action_out_proj`. It returns the velocity `v_t`.
- Convention (training `forward`, L317–329): `x_t = t·noise + (1−t)·actions`, `u_t = noise − actions`. Integration
  runs from t=1 (noise) to t=0 (data). The one-step clean estimate is **`a0_hat = x_t − t·v_t`**. A guidance step
  goes right after L409:
  `x_t ← x_t − λ(t)·∇_{x_t} C(unnorm(a0_hat))`, or it modifies `v_t`. A risk gate can use the spread of `a0_hat`
  across a small noise batch, or cost(a0_hat) at the first step(s), to decide whether to guide or escalate.
- The JAX twin is `src/openpi/models/pi0.py::Pi0.sample_actions` (L217), for parity checks.
- Policy wrapper: `src/openpi/policies/policy.py::Policy.infer` (L68). The `noise=` argument is already exposed, which
  is useful for paired comparisons. Extra kwargs go through `sample_kwargs`.

**Action normalization** (needed to express a cost in env units):
- Model output `x` is `(10, 32)`. Output transforms, in order: `Unnormalize` (quantile, `transforms.py` L149–178),
  then `LiberoOutputs` keeps the first 7 dims (`policies/libero_policy.py` L95–106).
- Quantile unnormalize: `a_env = (x + 1)/2 · (q99 − q01 + 1e-6) + q01` per dim. It is affine, so it is differentiable
  inside the loop. Stats are in `checkpoints/pi05_libero*/assets/physical-intelligence/libero/norm_stats.json`.
  - actions q01 = [-0.747, -0.796, -0.938, -0.116, -0.169, -0.195, -1]
  - actions q99 = [0.937, 0.859, 0.937, 0.140, 0.181, 0.312, 1]
- `a_env` is 7-d `[dx, dy, dz, drx, dry, drz, gripper]` OSC_POSE controller input in [−1, 1]. robosuite scales this
  to ≤ 0.05 m and ≤ 0.5 rad per control step (`osc_pose.json` output_max). Gripper −1 = open, +1 = closed.
  No delta/absolute transform is used for LIBERO (`extra_delta_transform=False`).
  So a Cartesian end-effector path for a chunk is approximately `eef_pos + 0.05·cumsum(a_env[:, :3])` (before
  controller tracking error), which gives a cheap differentiable proxy for an obstacle-distance cost.
- State input is quantile-normalized too, but **pi05_libero ignores state** (`discrete_state_input=False` and pi05 has
  no `state_proj`). The policy is vision + language only.

## 6. Scene definition and obstacle-insertion plan

- Scenes are BDDL files: `openpi/third_party/libero/libero/libero/bddl_files/<suite>/<task>.bddl`. They contain
  `(:regions ...)` (xy boxes on `main_table` or on fixtures), `(:fixtures ...)`, `(:objects ...)`, `(:init (On obj
  region))` and `(:goal ...)`.
- **The evaluation does not sample placements.** main.py calls `env.set_init_state(init_states[i])` with 50 fixed
  mujoco state vectors per task from `init_files/<suite>/<task>.pruned_init` (92-d for spatial t0). Adding an object
  changes the state dimension, so those vectors cannot be applied directly.
- **Prototype done** (`scripts/make_obstacle_variant.py`):
  1. Inject a new region + `(<cat>_obstacle_1 - <cat>)` + `(On ... main_table_obstacle_region)` into a copy of the
     BDDL (written to `perturbed_bddl/`).
  2. Build the env from it, call `reset()` (which samples the obstacle in its region), then copy every original
     joint's qpos/qvel **by joint name** from the original env after `set_init_state(init_states[i])`.
  3. Call `sim.forward()` and `regenerate_obs_from_state`.

  Verified on libero_spatial t0 / init 0 with a `milk` carton at table region (−0.01, 0.06)–(0.01, 0.08):
  - all 18 original joints copied, 1 new joint, state 92 → 105 dims;
  - it stays put through 10 settle steps;
  - side-by-side render in `logs/obstacle_variant.png`.

  A region overlapping the plate (0.02–0.04, 0.17–0.19) raised `RandomizationError`, so regions must avoid the
  existing objects' footprints. Next steps:
  - put the obstacle on the bowl→plate carry path (sweep regions, check collision-free at init);
  - optionally set its pose explicitly via its free joint instead of sampling;
  - save the perturbed init states to a new `.init` file so (instance, seed) pairs are reproducible.
  - Objects available: `libero/libero/envs/objects/` (HOPE groceries such as milk, ketchup, alphabet_soup, ...;
    Google scanned objects; turbosquid; articulated objects).
- A full perturbed-variant client = main.py with `_get_libero_env` pointed at the perturbed BDDL and the init done by
  joint-name copy (about 20 lines of change in our own copy of main.py; openpi's file stays untouched).

**LIBERO-Plus / LIBERO-PRO:** neither is on PyPI (`libero-plus`, `libero_pro` and similar names all return 404).
- **LIBERO-Plus** (github.com/sylvestf/LIBERO-plus) is a fork that replaces `libero` through `pip install -e .`. It
  also needs a **6.4 GB `assets.zip`** from HF (`Sylvest/LIBERO-plus`), `extra_requirements.txt` (`wand`, which needs
  the system ImageMagick, plus scikit-image) and `apt install libpython3-stdlib` (sudo). Not trivial, so not installed.
- **LIBERO-PRO** (github.com/Zxy-MLlab/LIBERO-PRO, about 360 MB) is a LIBERO fork with the same requirements as
  LIBERO. It also needs its `bddl_files` + `init_files` from HF (`zhouxueyang/LIBERO-Pro`). It should drop into a
  **copy** of the client venv (`uv venv` + same requirements + `pip install -e LIBERO-PRO`). Not installed.

## 7. Blockers / caveats

- No hard blockers. Everything that needs the GPU is deferred: closed-loop eval, JAX↔PyTorch parity, timing.
- Host RAM is the tight resource while the ToyBlocks eval runs (about 9 GB used by it, swap full).
  - The stock PyTorch server load needs about 15 GB of host RAM; `serve_pi05_pytorch.py` needs about 8 GB plus the
    mmap'd file.
  - The JAX server needs about 7 GB.
  - Run heavy CPU jobs inside `systemd-run --user --scope -p MemoryMax=...` so an OOM only kills our own process.
- The client venv uses Python 3.8 and torch 1.11+cu113 (CUDA in the client is unused). Software EGL rendering is
  slow, about 0.35 s/step.
