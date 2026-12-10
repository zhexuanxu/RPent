# RPent Unified RL Simulator Layer (`robots/rl`)

`robots/rl` provides a compact, uniform tool-calling interface (Harness v2), warm HTTP simulator pools, and standalone rollout/evaluation harness across all supported manipulation simulators (`libero`, `robotwin`, `robocasa`, `robodojo`, `metaworld`, `maniskill`, `robolab`, and `robouniverse`).

## Architecture

```
RLinf AgentLoop / Standalone Rollout
   │  HTTP (binary octet-stream /sessions/open & /execute, JSON /close & /pool/*)
   ▼
robots/rl/server.py  (thin CLI + re-export facade over robots/rl/pool/)
   ├── robots/rl/protocol/       (shared zero-heavy-dep wire, validation, conversation, SimPoolClient)
   ├── robots/rl/pool/           (NVML VRAM admission, PEAR FDTable/Kit/MPS/portable-cache hardening, warm UDS workers, SimPoolManager, SimPoolRouter, FastAPI app)
   ├── robots/rl/sft/            (EndpointPool, schedule/atomic save, rollout, CleanChain SFT export, Qwen3.5 verify)
   ├── robots/rl/toolkit.py      (RLToolkit, ordered action-batch execution, observe=, jaw_mm)
   ├── robots/rl/perception.py   (RecordedPerception, SAM3 segmentation, RGB-D back-projection)
   ├── robots/rl/envs/
   │     ├── registry.py         (single source of truth EnvSpec + WorkerBackend for all 7 sims)
   │     ├── servo.py            (shared CartesianServoMixin, ControlConfig, Measurement)
   │     ├── libero.py           (LocalLiberoEnv + LiberoRLPrimitives)
   │     ├── robotwin.py         (LocalRoboTwinEnv + RoboTwinRLPrimitives)
   │     ├── metaworld.py        (LocalMetaWorldEnv + MetaWorldRLPrimitives)
   │     ├── maniskill.py        (LocalManiSkillEnv + ManiSkillRLPrimitives)
   │     ├── robocasa.py         (RoboCasaRLPrimitives)
   │     ├── robodojo.py         (RoboDojoRLPrimitives)
   │     └── robolab.py          (RoboLabRLPrimitives)
   ├── robots/rl/geometry.py     (camera projection, back-projection, PNG encode/overlay)
   ├── robots/rl/units.py        (centimetre/metre translation, publish_tool_schema)
   └── robots/rl/prompts/        (shared & per-simulator prompt templates)
```

## Key Design & Harness v2 Protocol Features

1. **Isolated per-service environments (`tools/rl/serve.py`)**:
   A single YAML file supervises the SAM3 GPU pool and one warm `SimPoolManager` per simulator, each running under its own isolated Python venv (`envs/sam3`, `envs/libero`, `envs/robotwin`, `envs/robodojo`, `envs/robolab`, `envs/metaworld`). Reference templates:
   - `tools/rl/sim_services.example.yaml` — single-node 8-GPU layout (GPUs 0–3 RL, GPUs 4–7 sims + SAM3).
   - `tools/rl/sim_services_5env_h100.example.yaml` — dedicated 8× 80 GB H100 5-Env + 8× SAM3 node (`144` concurrent slots) paired with 6-node 27B Async GRPO.
   - `tools/rl/sim_services_4env_sft_h100.example.yaml` — dedicated 8× 80 GB H100 4-Env + 8× SAM3 SFT collection node (`208` concurrent slots across `libero`, `robotwin`, `robolab`, `metaworld`).
   - `tools/rl/sim_services_48gpu.example.yaml` — multi-node `SimPoolRouter` + sleepable collocated pools layout.
   - `tools/rl/sim_services_pear80_stage1_5env_h100.example.yaml` — 80-GPU Stage 1 (Steps 1–65) 5-Env PEAR 1-slot + CUDA MPS template (`556` workers/node = `1,112` slots across 2×8×H100 env nodes).
   - `tools/rl/sim_services_pear80_stage2_7env_h100.example.yaml` — 80-GPU Stage 2 (Steps 66–120) 7-Env PEAR 1-slot + CUDA MPS template (`444` workers/node = `888` slots across 2×8×H100 env nodes).
   - `tools/rl/sim_services_pear80_stage3_7env_sim2real_h100.example.yaml` — 80-GPU Stage 3 (Steps 121–200) Sim2Real 7-Env PEAR 1-slot + CUDA MPS template (`444` workers/node = `888` slots, `RPENT_SIM2REAL_CONFIG=stage3`, `robolab` shoulder randomization, `robopaint` Sim2Real isolation).
   - `tools/rl/sim_routers_pear80_7env.example.yaml` — compute-head 7-Env `SimPoolRouter` template aggregating 2 dedicated 8×H100 simulator nodes on ports `28561–28567`.
2. **Full-concurrency warm worker pools with crash detection & retry**:
   Each `SimPoolManager` pre-warms `workers` processes pinned round-robin across configured GPUs, matches handshakes by explicit `--worker-id`, exposes `workers_target` / `workers_total` / `workers_idle` / `active_sessions` on `GET /health`, polls `proc.poll()` every `0.5s` during startup to catch transient simulator crashes immediately (retrying up to `3×`), and guards `_replace_worker()` with an idempotent `replaced` flag so concurrent cohort aborts never leak or double-respawn workers.
3. **Tier 1 Lossless + Tier 2 `render_quality` (`high` | `fast`) + PEAR Single-Slot IsaacSim Hardening**:
   - **Shared Infra**: Lightweight `python -m robots.rl.pool.worker` entry (no FastAPI/uvicorn inside sim workers), `MALLOC_ARENA_MAX=2` + `malloc_trim(0)`, sparse 2D `depth_m` + `back_project_pixels()` (zero `(H,W,3)` world maps), task-affinity warm worker matching, and SAM3 `torch.inference_mode()` + `--no-inst-interactivity`.
   - **LIBERO**: Direct in-process `ControlEnv` + `mujoco.Renderer` (`vopt.geomgroup=[0,1,1,0,0,0]`, `vopt.sitegroup=0`), stdlib `zipfile`+`pickle` `.pruned_init` loader (zero `torch` import, zero `SubprocVectorEnv`), same-task warm reuse, and `fast` mode `512²` + node-local `≤512px` XML texture cache.
   - **MetaWorld**: `@lru_cache` `MT1` templates, same-task warm reuse, `sitegroup=0`, `fast` mode `512²` (`offsamples=0, shadowsize=512, ref=0`).
   - **ManiSkill**: `sapien_cpu`, single-camera on-demand capture, static-asset warm reuse (`reconfigure=False`), `fast` mode `512` + `default` shader + `r8g8b8a8unorm` Color (`shadow=False`, `human_render 16²`).
   - **RoboTwin**: CuRobo default planner skipping unused `motion_gen_batch` before construction, same-task warm reuse, `defer_unrecorded_capture=True`, 3-camera-only `take_picture()`, `fast` mode SAPIEN `"default"` rasterization with `left_camera.near = right_camera.near = 0.01`, preserved `load_camera()` RNG sequence, and default float32 Color.
   - **RoboLab & RoboDojo (PEAR Single-Slot + CUDA MPS)**: Persistent `slots_per_worker=1` IsaacSim runtimes (`isaac_pear.py`: single-threaded `presize_fd_table(16384)`, `present/enabled=false`, `shrink_openexr_pools(2)`, `libno_inotify.so`, per-GPU `MPSDaemon`, and pre-warmed per-worker `--portable --portable-root` caches in RAM), with RoboDojo IK-only `CuroboPlanner` + closed-loop waypoint `MotionController` and RoboLab dynamic straight-elbow DLS damping.
   - Setting `record_artifacts=True` preserves full frame capture and MP4/rollout artifacts for evaluation.
4. **Zero-Base64 binary transport**:
   When a client sends `Accept: application/vnd.rpent.execute+octet-stream`, both `POST /sessions/open` and `POST /sessions/{sid}/execute` stream a length-prefixed binary frame (`[u32 meta_len][utf8 JSON meta][u32 num_images][u32 img_len][raw PNG bytes]...`), with Base64 JSON fallback when not requested. `EpisodeConversation` stores lightweight `rpent-image://<fid>` placeholders plus raw PNG `bytes` references without eager Base64 encoding or deep copies across turns.
5. **Harness v2 protocol**:
   - **Compact feedback (F1)**: `coordinates` and `position_unit` are emitted only on `initial_observation` and whenever `frame_version` changes (e.g., RoboCasa `move_base`/`move_lift`); `execute_actions` returns compact per-item outcomes and a single top-level `final_state` with uniform rounding (`xyz` 4dp m → 2dp cm, `orientation_rpy` 3dp rad, `opening` 3dp).
   - **Per-environment default display resolution (F2)**: When `image_size=None` (default), `libero` / `robocasa` / `metaworld` display `512×512` (preserving native `1024×1024` RGB-D for SAM3/depth), `robolab` displays `768×432` (preserving native `1280×720`), and `robotwin` (`320×240`) / `robodojo` (`640×480`) remain native.
   - **Optional physical `jaw_mm` (F3)**: `--include-jaw-mm` / `OpenRequest.include_jaw_mm` exposes measured inner-pad clearance in millimetres for environments with physical gripper calibration (`state["jaw_mm"]` for single-arm, `state[arm]["jaw_mm"]` for dual-arm; unaffected by centimetre scaling).
   - **Dynamic batch compaction (F4)**: `--context-management dynamic` triggers at the token high-water mark to strip older intermediate images (`[image omitted]`) and older assistant `reasoning_content` in one batch while preserving `messages[0]` (including step=0 opening images) and full action/tool text, falling back to `base` sliding window only if still over budget.
   - **Step-0 opening images & `execute_actions(..., observe=...)` (F5)**: `POST /sessions/open` streams `step=0` all-camera PNGs via binary framing through both `SimPoolManager` and `SimPoolRouter`; `execute_actions` accepts optional `observe` (`"none"`, `"all"`, or a declared camera name) to capture post-batch RGB in one turn while keeping `view_env` for motion-free inspection.

## Deploying Simulator & SAM3 Pools

Copy and edit one of the templates under `tools/rl/`, then run:

```bash
ulimit -n 1048576
PYTHONPATH=/path/to/RPent \
  python tools/rl/serve.py --config /path/to/sim_services.yaml
```

> **PYTHONPATH isolation rule**: Keep global `env.PYTHONPATH` in `serve.py` YAML restricted to `RPent` only, and scope `RLinf` exclusively under `simulators.libero.env.PYTHONPATH`. Putting workspace `RLinf` in global `PYTHONPATH` shadows RoboDojo's installed `rlinf.envs.sim.robodojo` package.

Verify pool health:

```bash
for port in 28561 28562 28563 28564 28565; do
  echo "=== :$port ===" && curl -s "http://127.0.0.1:${port}/health" && echo
done
```

### Dedicated 8× 80 GB H100 5-Env Node Sizing (Paired with 27B Async GRPO)

When running large-model (e.g., 27B) multi-node collocated async GRPO (6 RL nodes = 48 GPUs) paired with 1 dedicated 8× 80 GB H100 simulator + SAM3 node (`tools/rl/sim_services_5env_h100.example.yaml`), size the pools around IsaacSim's per-worker VRAM footprint:

| Service | Port | Workers | GPU Mapping | VRAM Profile |
| :--- | :---: | :---: | :--- | :--- |
| **SAM3 Pool** (`max_pending=2048`) | `28520` | `8` | `0..7` (1/GPU) | `~2.5 GiB` / GPU |
| **LIBERO** (`libero_type=pro`, EGL) | `28561` | `40` | `0..7` (5/GPU) | Lightweight EGL |
| **RoboTwin** (SAPIEN / Vulkan) | `28562` | `32` | `0..7` (4/GPU) | Lightweight Vulkan |
| **RoboDojo** (IsaacSim 5.0) | `28563` | `16` | `0..7` (2/GPU) | `~11.5–12.5 GiB` / worker |
| **RoboLab** (IsaacSim 5.0) | `28564` | `16` | `4..7, 0..3` (2/GPU, staggered) | `~11.5–12.5 GiB` / worker |
| **MetaWorld** (MuJoCo EGL) | `28565` | `40` | `0..7` (5/GPU) | Lightweight EGL |
| **Total** | | **144 sim + 8 SAM3** | **8× 80 GB H100** | **Peak `~58–65 GiB / 81.5 GiB` / GPU** (`~16–23 GiB` headroom) |

#### Pre-Flight Checklist for a Dedicated 5-Env Simulator Node

1. **8-GPU Simultaneous Vulkan Pre-Flight**: A single GPU with a wedged Vulkan context can pass CUDA/NCCL/EGL checks yet segfault IsaacSim with `VkResult: ERROR_DEVICE_LOST` (`EXIT=139`). Always verify simultaneous `SimulationApp` startup across all 8 GPUs before designating a node as the simulator host; assign any Vulkan-impaired node to pure CUDA RL training instead.
2. **Air-Gapped Offline IsaacSim Nucleus Alias (`omniverse.toml`)**: IsaacSim USD scenes (notably RoboDojo) embed S3 Nucleus URLs (`https://omniverse-content-production.s3-us-west-2.amazonaws.com/...`). Even when `--/persistent/isaac/asset_root/*` is set, USD asset references hang for `300s` in air-gapped clusters unless **node-local** `/root/.nvidia-omniverse/config/omniverse.toml` exists on every simulator node:
   ```toml
   [aliases]
   "https://omniverse-content-production.s3-us-west-2.amazonaws.com/" = "file:///path/to/rpent_ppo/assets/isaac_nucleus/"
   "http://omniverse-content-production.s3-us-west-2.amazonaws.com/" = "file:///path/to/rpent_ppo/assets/isaac_nucleus/"
   ```
   Stage `omniverse.toml` on shared storage and copy it to `/root/.nvidia-omniverse/config/omniverse.toml` on every node during cluster provisioning.
3. **Native Graphics Libraries (Never Mix CUDA Forward-Compat)**: Keep simulator `LD_LIBRARY_PATH` on native host libraries (`/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64`). Prepending `/usr/local/cuda/compat` (required for PyTorch/SGLang on `535.x` drivers) breaks Vulkan/EGL inside simulator processes.

### Simulator-Specific Setup Notes

#### RoboUniverse

RoboUniverse supports Harness v2 evaluation and mixed-environment RLinf rollouts
with a final verifier. The training client collects that verifier's verdict when
the model or a budget ends an episode.

Install [the simulator dependencies](../../requirements/rl-robouniverse.txt)
in the Isaac Sim 5.1 interpreter. Set `ROBOUNIVERSE_RLINF_ROOT` to the RLinf
checkout with the catalog and materializer from [RLinf PR #1935](https://github.com/RLinf/RLinf/pull/1935).
The tested revision is [`2cda145f`](https://github.com/QuanluZhang/RLinf/tree/2cda145f96af6bc8346835cbb2437ab2e8146b1c/rlinf/envs/sim/robouniverse).
Set `ROBOUNIVERSE_SIM_PYTHON` to the simulator interpreter,
`ROBOUNIVERSE_DATA_ROOT` to the published catalog and case archives, and
`RPENT_ROBOUNIVERSE_ASSET_CACHE` to reuse downloaded assets.

Set `task.reuse_runtime=true` to keep an Isaac Sim process for the next
episode of the same case. Native reset clears the scene, action counters and
verifier result. Artifact-recording episodes use isolated processes. The pool
prefers a matching idle process and evicts an idle runtime when a fresh opening
needs its GPU memory. Cold openings default to 10 GiB free and an 8 GiB reservation.

```bash
python -m robots.rl.server serve --env robouniverse --workers 1 --gpus 0 \
  --port 28568
```

Open a case with `"task":{"environment":"robouniverse","case":"000350_drawer_slide","seed":0}`.
The opening observation supplies the external and wrist RGB images and measured
joint positions. When the robot mount is calibrated, the default tools are
`move_to` and `set_gripper`, with TCP positions in mounting-frame centimetres.
The origin is the single base or the midpoint of the two bases. +X points
forward, +Y points left and +Z points up. Nonparallel dual-arm mounts require
an explicit `forward_in_world` in the calibration.
RPent checks live USD link poses against its Franka chain or the case's
materialized AgileX URDF. For cases that hide the live stage, built-in mounts
apply to matching archive digests. Use `ROBOUNIVERSE_KINEMATICS_DIR/<case>.json`
to supply calibration for additional cases.

Use `task.control_space=cartesian` to require calibrated control for training.
The default `auto` uses native joints when calibration is unavailable. Use
`task.control_space=joints` to replay raw joint targets. With SAM3 configured,
`segment` returns a 2D mask ID and image-space box. Back-projection requires RGB-D.

Long Cartesian moves follow bounded TCP waypoints. A blocked closing command returns the measured opening
after it settles, so a following lift can continue in the same action batch.

In joint mode, `task.joint_target_ticks` defaults to `1`. Set it to `4` to
hold each target for up to four control ticks and stop early when every
measured joint reaches its tolerance of 0.05 rad or 0.002 m. A partial
result reports the largest normalized joint error and stops the batch.

Set `task.confirm_finish=true` to have the first model-issued `finish`
return an overview. The model can continue operating or call `finish`
again for official verification. Reaching the physics step limit grades
the final state immediately. An open response with `"finalize_on_exit":true`
tells the rollout client to collect the verifier's verdict, including when the
planner stops before calling `finish`. Send
`{"name":"finish","arguments":{},"finalize":true}` to the execute endpoint. Later finalization
requests return the cached verdict.

#### MetaWorld

Install `requirements/rl-metaworld.txt` in an isolated Python 3.11 environment and enable headless EGL rendering (`MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`):

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  python -m robots.rl.server serve \
  --env metaworld \
  --workers 16 \
  --gpus 4 5 6 7 \
  --port 28565 \
  --sam3-endpoint http://127.0.0.1:28510
```

Open a session with an MT50 task name (e.g. `pick-place-v3`) and a native task index `0..49` in `seed`. The fixed-wrist Sawyer enforces a strict 4-DoF `move_to` schema (`xyz`-only, rejecting `orientation_rpy`) plus `set_gripper`, reports calibrated live `pose.orientation_rpy`, provides `corner2` and `gripperPOV` views, and honors the configured `max_episode_steps` (default `10000`).

#### ManiSkill

Install the native ManiSkill worker on Linux with CUDA and Vulkan:

```bash
python -m pip install -r requirements/rl-maniskill.txt
```

Set `MS_ASSET_DIR` to the installed ManiSkill assets and start the shared SAM3 service with its checkpoint. The worker uses this service for the `segment` tool. Enable the `maniskill` pool in `tools/rl/sim_services.example.yaml`, or start a single worker:

```bash
python -m robots.rl.server serve --env maniskill --workers 1 --gpus 0 \
  --port 28567 --sam3-endpoint http://127.0.0.1:28510
```

The [ManiSkill adapter](envs/maniskill.py) supports 22 RGB-D tasks. Nineteen use single-arm or dual-arm robots with grippers. DrawSVG, DrawTriangle, and PushT use a Panda arm with a fixed stick controlled through `move_to`.

#### RoboLab DROID

Use Linux x86-64, Python 3.11, and a CUDA 12.8-compatible NVIDIA driver with Vulkan support (with Git LFS and FFmpeg installed):

```bash
git clone https://github.com/NVlabs/RoboLab.git /path/to/RoboLab
git -C /path/to/RoboLab checkout b6cfcf6ccd2113c4cd216d35b33024a7d5691da
git -C /path/to/RoboLab lfs pull
python3.11 -m venv /path/to/envs/robolab
/path/to/envs/robolab/bin/python -m pip install \
  -r requirements/rl-robolab.txt -e /path/to/RoboLab -e .
```

Install RoboLab in editable mode so tasks resolve assets beside the source. The [DROID task catalog](../robolab/task_catalog.json) lists 120 task IDs and native instructions (`"task": {"task_name": "BananaInBowlTask", "seed": 0}`). Export `OMNI_KIT_ACCEPT_EULA=Y` (exact `"Y"`) in the simulator environment. Each worker keeps one Isaac application warm and rebuilds a seeded USD scene per episode.

Integration test:

```bash
RPENT_RUN_ROBOLAB_INTEGRATION=1 RPENT_ROBOLAB_GPU=4 \
  /path/to/envs/robolab/bin/python -m pytest -s -q tests/e2e_tests/robolab
```

## Standalone Evaluation & SFT Data Collection

Run standalone episodes or large-scale resumable SFT trajectory collection against any OpenAI-compatible serving endpoint (local SGLang continuous-batching replicas or remote APIs) with the exact same Harness v2 conversation, dynamic compaction, and binary transport.

See the full teammate guide in **[`SFT_DATA_COLLECTION.md`](./SFT_DATA_COLLECTION.md)** for multi-node dual-teacher collection, interrupt/resume, sharding, `robots/rl/sft_export.py` (`ms-swift` / `Qwen3.5-4B` format verification), and `swift sft` training flags.

Quick example:

```bash
python -m robots.rl.rollout \
  --model-url http://127.0.0.1:30000/v1 \
  --model-name Qwen3.8-27B \
  --sim-url http://127.0.0.1:28561 \
  --tasks-jsonl /path/to/data/libero/eval.jsonl \
  --output-dir /path/to/eval_out \
  --concurrency 8 \
  --max-turns 50 \
  --max-tokens 16384 \
  --context-management dynamic \
  --include-jaw-mm \
  --request-timeout-s 1200 \
  --resume
```

## Multi-Node Routers & Sleepable Collocated Pools

For topologies that aggregate simulator pools across multiple hosts or collocate simulators on RL training GPUs (`tools/rl/sim_services_48gpu.example.yaml`), `robots/rl/server.py` provides:

- **`SimPoolRouter` (`python -m robots.rl.server router`)**: Fronts multiple remote `SimPoolManager` HTTP backends with capacity-weighted least-loaded placement (`_reserved / _capacity`), transparent binary `/open` and `/execute` passthrough, aggregated `GET /health`, and fan-out `/cohorts/{id}/close` and `/pool/{sleep,wake}` endpoints.
- **Sleepable collocated pools (`--sleepable`)**: Collocated RL+simulator nodes mark `sleepable: true` so RLinf can call `POST /pool/sleep` before Megatron backward to release VRAM and `POST /pool/wake` after weight sync, while dedicated simulator nodes (`sleepable: false`) stay continuously warm.
- **High-concurrency SAM3 queue (`max_pending: 2048`)**: `HttpRpcServer.request_queue_size` is set to `2048` so hundreds of concurrent visual episodes never hit socket backlog drops.

## Production Issues & Fixes Reference

### 1. Multi-Simulator 5-Env & IsaacSim Runtime Pitfalls

| Symptom / Failure | Root Cause | Fix & Operational Guidance |
| :--- | :--- | :--- |
| **RoboDojo fails importing `rlinf.envs.sim.robodojo.assets` when co-deployed with LIBERO** | Putting workspace `RLinf` in global `PYTHONPATH` shadows RoboDojo's installed `rlinf.envs.sim.robodojo` package. | Restrict global `env.PYTHONPATH` in `serve.py` YAML to `RPent` only; scope `RLinf` strictly under `simulators.libero.env.PYTHONPATH`. |
| **IsaacSim 5.0 / 5.1 crashes on NVIDIA `535.x` drivers (`createDLSSContext` segfault / driver version error)** | `535.x` drivers fail Kit's driver check and segfault inside NGX/DLSS initialization. | Export `OMNI_KIT_ACCEPT_EULA=Y`, `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json`, native `LD_LIBRARY_PATH` (no `/usr/local/cuda/compat`), and `RPENT_ISAAC_KIT_ARGS="--/rtx/verifyDriverVersion/enabled=false --/ngx/enabled=false --/rtx/post/aa/op=0 --/rtx-transient/dlssg/enabled=false"`. |
| **RoboDojo `/sessions/open` hangs `300s` (`did not announce its endpoint`) on air-gapped nodes** | USD scenes embed S3 Nucleus URLs that stall unless redirected offline via node-local `omniverse.toml`. | Install `/root/.nvidia-omniverse/config/omniverse.toml` mapping S3 Nucleus URLs to the local `isaac_nucleus/` mirror on every simulator host, and pass `--/persistent/isaac/asset_root/{default,cloud,nvidia}` in `RPENT_ISAAC_KIT_ARGS`. |
| **RoboDojo worker fails on open (`missing expected_meta`, `curobo.yml`, or `Eval_Layout/arx_x5/<seed>/` not found)** | `RoboDojoEnvClient` needs `expected_meta` and `ROBODOJO_ASSETS_ROOT`; `curobo.yml` holds absolute paths; `seed ∈ {0,1,2}` selects the layout directory while `layout ∈ [0..19]` selects the JSON file. | Run `update_embodiment_config_path.py` after relocating assets, generate task JSONLs with `seed ∈ {0,1,2}` and `layout ∈ [0..19]`, and let `robots/rl/server.py` wire `expected_meta` and `ROBODOJO_ASSETS_ROOT`. |
| **IsaacSim cold-start segfault stalls `SimPoolManager.start()` for `240s`** | Waiting solely on the readiness future missed immediate child exits. | `robots/rl/server.py` polls `proc.poll()` every `0.5s` for immediate crash detection and retries failed spawns up to `3×`. |
| **Single-GPU Vulkan `VkResult: ERROR_DEVICE_LOST` (`EXIT=139`)** | A GPU with a wedged Vulkan driver state can still pass CUDA/NCCL/EGL checks while crashing every `SimulationApp` launch. | Pre-flight all 8 GPUs with simultaneous `SimulationApp` checks; keep Vulkan-faulty nodes on pure CUDA RL and assign only 8/8 Vulkan-healthy nodes to IsaacSim pools. |
| **Dedicated 5-Env simulator node OOMs when oversubscribing IsaacSim workers** | Each active IsaacSim worker (`robodojo` / `robolab`) peaks at `~11.5–12.5 GiB` VRAM. | Cap IsaacSim at `4` workers/GPU (`16 RoboDojo + 16 RoboLab` staggered across 8× 80 GB GPUs) alongside `40 LIBERO + 40 MetaWorld + 32 RoboTwin + 8 SAM3` (`~58–65 GiB / 81.5 GiB` peak). |
| **RoboLab `WhiteMugInCenterOfTableTask` crashes on open with `AttributeError: ... has no attribute 'bowl'`** | Upstream RoboLab declares `bowl` / `banana` in `contact_object_list` even though `objects_around_table.usda` lacks those scene prims. | `_install_contact_object_guard()` in `robots/robolab/episode_server.py` wraps `create_contact_sensors` before task registration and filters out phantom `contact_object_list` names absent from `env_cfg.scene`. |
| **`httpx.ReadTimeout` in `robots/rl/rollout.py` under heavy 27B thinking concurrency** | Large thinking models (`max_tokens=16384`) serving 10+ concurrent multimodal turns can exceed the default `600s` client timeout. | Increase `--request-timeout-s` (e.g., `1200`–`3600`) and inspect `<ep_dir>/outcome.json` or logs to separate LLM latency from simulator pool errors. |

### 2. Multi-Node & Cross-Cluster Transport Pitfalls

| Symptom / Failure | Root Cause | Fix Implemented |
| :--- | :--- | :--- |
| **`EMFILE: Too many open files` / `SIGABRT`** under 100–384 concurrent sessions | Default container `ulimit -n 1024` is exhausted by concurrent HTTP sockets, Unix sockets, and Ray/Gloo channels. | `robots/rl/server.py` and `tools/rl/serve.py` automatically raise `RLIMIT_NOFILE` to `min(hard, 1048576)`; launch scripts also set `ulimit -n 1048576`. |
| **`httpx.RemoteProtocolError: Server disconnected without sending a response`** | `uvicorn`'s default `timeout_keep_alive=5` raced with `httpx`'s `keepalive_expiry=5.0`, and transport errors surfaced as HTTP `500`. | Raised uvicorn `timeout_keep_alive=300` in `server.py`, set `SimPoolRouter` `keepalive_expiry=30.0`, and mapped `httpx.TransportError` to HTTP `503` for clean client retries. |
| **SAM3 RPC connection drops during rollout bursts** | Default `ThreadingHTTPServer.request_queue_size = 256` overflowed during simultaneous segmentation bursts. | Raised `HttpRpcServer.request_queue_size = 2048` in `rpent/utils/rpc/http_rpc.py` and set `sam3.max_pending: 2048`. |
| **Proxy interception on internal VPC / loopback HTTP** | Container `HTTP_PROXY` variables hijacked internal simulator pool traffic. | Set `trust_env=False` in `SimPoolRouter` / clients and explicitly clear `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` + set `NO_PROXY` in `serve.py` YAML. |
| **Intermittent 0-byte reads on shared BeeGFS/NFS under high concurrency** | Concurrent opens of MuJoCo meshes and Python packages across dozens of workers trigger distributed-FS short-reads. | Stage `envs/`, `assets/`, and repos into node-local RAM tmpfs (`/dev/shm/rpent_ppo`, symlinked at `/tmp/rpent_ppo`) when running on affected shared filesystems. |

### 3. Fast Batched Cold-Start, `/dev/shm` Staging & 3-Layer OOM Fault Tolerance

- **Stage simulator runtimes onto node-local `/dev/shm` tmpfs on every Env host (both H100 and A100)**: Use `python tools/rl/stage_shm.py --stage-root /dev/shm/rpent_ppo ...` to copy `RPent`, `RLinf`, simulator venvs, `.python`, `sam3.pt`, and simulator assets onto RAM tmpfs (automatically rewriting `pyvenv.cfg`, shebangs, and `.pth` entries) so worker spawns, Python imports, and asset loads never stall on shared BeeGFS/NFS metadata contention.
- **Fast batched spawn + full open concurrency**: Default `max_concurrent_spawns: 16` across all simulator hosts so warm worker pools start quickly without CPU/IO storms, and **never** throttle `/sessions/open` with `RPENT_MAX_CONCURRENT_OPENS`.
- **3-layer OOM & crash resilience** (`robots/rl/pool/` + `tools/rl/serve.py` + RLinf `agent_loop.py`):
  1. **Layer 1 (`SimPoolManager` single-host pre-open estimation + post-OOM self-healing)**: Reads per-GPU free VRAM via lightweight cached `ctypes` NVML (`nvidia-smi` fallback, zero CUDA context in manager), selects the idle worker on the GPU with highest effective free VRAM (`actual_free - in_flight_open_reservation`), reconciles in-flight open reservations FIFO against actual NVML free-VRAM drops (preventing double-counting during concurrent opens, with object-identity reservations), pauses new opens briefly when all GPUs are below `--min-free-vram-gb` (defaults: `5.0` GiB RoboTwin, `2.0` GiB LIBERO/ManiSkill, `6.0` GiB RoboLab/RoboDojo; `--open-est-vram-gb`: `2.0` / `0.8` / `3.0` GiB; `--open-vram-wait-timeout-s`: `15s`), and on CUDA/Vulkan OOM or worker crash immediately kills/respawns the worker and retries on another GPU with exponential backoff before returning HTTP `503`. Mid-execute OOM/crashes also immediately recycle the worker and return HTTP `503`.
  2. **Layer 2 (`SimPoolRouter` cross-host failover)**: On retryable backend open errors (`502`/`503`/`504`, OOM `500`, or transport drops), releases the reservation, puts the failing backend in brief cooldown (`--failover-cooldown-s`, default `10s`), and automatically fails over to another healthy backend host.
  3. **Layer 3 (RLinf `RPentAgentLoopWorker` client backoff + `GroupDiscarded` isolation)**: Retries infrastructure errors with exponential backoff (`max_infra_retries: 3`, `infra_retry_backoff_s: 5.0`); if retries are still exhausted in async mode, `RPentEpisodeError` (subclass of `GroupDiscarded`) cleanly cancels and discards only that single group (bounded by `rollout_buffer.max_dropped_groups_per_step`) instead of terminating distributed training.

## RoboPaint

Run single-attempt RoboPaint episodes with the AgentArk Unity 1.0.5 player, the Task 107 assets, and a versioned reference dataset. Each simulator host needs the same dataset contents under `ROBOPAINT_DATASET_ROOT`. References and Stage 2 masks are 1024×725 PNG files, addressed by paths relative to that root and verified by SHA-256 on open.

The `robopaint-20261202-v2` release contains 400 Stage 1 references, 500 Stage 2 references with subject masks, and 400 manually approved Stage 3 references. The package includes the full catalog, the 600-task and 30-task manifests, and both RLinf training manifests under `rlinf/`. From the unpacked dataset directory, run `sha256sum --quiet -c SHA256SUMS` before using it on a new host.

### Start the Reward Service

Use a separate Python 3.12 environment and reserve a GPU outside the Unity and training allocations. The example uses physical GPU 7 for scoring and GPU 4 for Unity. The service authenticates its frozen DINOv2 and SigLIP checkpoints on startup. Use the default model sources to fetch the pinned snapshots or pass local snapshot directories with `--dino-model`, `--siglip-model`, and `--local-files-only`.

```bash
uv venv --python 3.12 .venv-robopaint-reward
uv pip install --python .venv-robopaint-reward/bin/python -e '.[robopaint-reward]'
CUDA_VISIBLE_DEVICES=7 .venv-robopaint-reward/bin/python -m robots.rl.reward.server \
  --host 127.0.0.1 --port 28569 --device cuda:0
```

Check `http://127.0.0.1:28569/health` for the frozen scorer version (`robopaint-v4.1-3bdd828bb21b`) before starting Unity workers.

The dedicated 4090 D profile (same frozen DINOv2 + SigLIP backbone as `robopaint-v4.1-3bdd828bb21b`, measured on `robopaint-v3-10b2b10fa3b1`) completed all 114 HTTP requests on 18 non-official references. The profile used 6 warm-up requests, 36 serial requests, and 72 requests in pairs. Peak device memory was 1,535 MiB. After shutdown, GPU memory returned to its 7 MiB baseline, the CUDA process exited, and the port was released.

| Scorer latency on dedicated 4090 D | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: |
| Server queue | 0.132 | 142.504 | 143.427 |
| Server inference | 143.079 | 159.694 | 161.311 |
| Client round trip with two concurrent requests | 149.394 | 305.261 | 307.187 |

A future deployment that shares the scorer GPU with training needs one service owner to stop new score requests, drain in-flight requests, and verify GPU memory release before loading the actor. After waking the scorer, verify that it can score before reopening the simulator pool.

### Start the Unity Pool and Router

Install the worker dependencies in a Python 3.10.12 environment. On the simulator host, start a private NVIDIA Xorg display `:104` for GPU 4 by PCI BusID with `-nolisten tcp`. Use `AllowEmptyInitialConfiguration` and `UseDisplayDevice "None"` for headless rendering. Verify that `DISPLAY=:104 glxinfo -B` reports the NVIDIA renderer. Export `XAUTHORITY` if the display requires it. RoboPaint uses OpenGL through Xorg. Keep `--sam3-endpoint` unset for the RGB-only tool set.

In a separate shell from the repository root, set the paths to your unpacked Unity player and dataset, then start two warm workers.

```bash
uv venv --python 3.10.12 .venv-robopaint
uv pip install --python .venv-robopaint/bin/python -r requirements/rl-robopaint.txt
source .venv-robopaint/bin/activate
export AGENTARK_ENV_PATH="$HOME/robopaint/runtime/AgentArk.x86_64"
export ROBOPAINT_DATASET_ROOT="$HOME/robopaint/robopaint-20261202-v2"
DISPLAY=:104 python -m robots.rl.server serve \
  --env robopaint --gpus 4 --workers 2 --port 28566 --sleepable \
  --max-episodes-per-worker 6 --reward-endpoint http://127.0.0.1:28569 \
  --log-dir logs/robopaint
```

Start the router in another worker shell (use `:28566` as the canonical RoboPaint endpoint in multi-env clusters to avoid colliding with ManiSkill on `:28567`; run local backends on `:28576` when co-located on one host). Point `--backends` at one or more healthy RoboPaint pools. Check the router's `/health` for two idle workers before starting the two-episode RLinf check.

```bash
source .venv-robopaint/bin/activate
python -m robots.rl.server router --env robopaint --port 28566 \
  --backends http://127.0.0.1:28576
```

For supervised startup, use [the service configuration example](../../tools/rl/sim_services.example.yaml). On a RoboPaint-only node, omit the `sam3` section and enable `robopaint_reward` and `simulators.robopaint` in the local copy. When the scorer runs on a separate host, set `reward_endpoint` to its URL and enable the local simulator only. For a multi-GPU Unity pool, set `displays` to map each physical GPU to its own NVIDIA Xorg display.

```bash
python tools/rl/serve.py --config /path/to/robopaint-services.yaml --only robopaint_reward,robopaint
```

### Run a Reference Task

Export `MODEL_URL` as your OpenAI-compatible `/v1` URL and `MODEL_NAME` as its served model ID. In a worker shell with the same dataset root, generate a one-line manifest from the first Stage 1 reference and run it through the router.

```bash
python tools/rl/jobs/prepare_robopaint.py \
  --dataset-root "$ROBOPAINT_DATASET_ROOT" --dataset-version robopaint-20261202-v2 \
  --reference stage1/stage1_0001/reference.png --output-dir manifests/robopaint
python -m robots.rl.rollout --model-url "$MODEL_URL" --model-name "$MODEL_NAME" \
  --provider openai --sim-url http://127.0.0.1:28566 --concurrency 1 \
  --max-actions-per-call 16 --max-episode-steps 32 --max-turns 80 \
  --tasks-jsonl manifests/robopaint/robopaint-smoke.jsonl --output-dir runs/robopaint
```

The opening displays the reference, overhead camera, and side camera in that order. With the default display width of 512, the reference is 512×362 and both cameras are 512×384. Use `view_env` to observe the two cameras, `execute_actions` for a batch of waypoints, and `submit_painting` to finish. Waypoint positions are in centimeters. The native horizon is the lower of the task's `max_steps_per_attempt` and the requested simulator step limit.

An explicit submission or native step limit returns a continuous reward in `[0,1]` with a separate terminal reason. The reward service receives the verified native canvas as PNG bytes. RPent reports success at `reward >= 0.5`. Closing or canceling a session releases resources. RLinf records zero reward when a policy exhausts its turn limit.

With artifact recording disabled, regular actions and observations produce no per-step files. Unity uses temporary staging files during native initialization and terminal export. Session cleanup removes those files.

### Export the 600-Task Standard Subset

`tools/rl/jobs/export_robopaint_subset.py` writes the deterministic 600-task standard subset and the 30-task evaluation set from a released dataset. It reads `catalog.jsonl` and `sources_and_licenses.jsonl`, reuses the existing images, and verifies the SHA-256 of every selected reference and Stage 2 subject mask. For `robopaint-20261202-v2`, it also requires an accepted review entry for each of the 400 Stage 3 reference hashes and verifies the full Stage 3 pool's cross-reference pHash distance.

```bash
python3 tools/rl/jobs/export_robopaint_subset.py \
  --dataset-root "$ROBOPAINT_DATASET_ROOT" \
  --out-dir manifests/robopaint-600 \
  --seed 107
```

`--seed` defaults to `107` and `--eval-count-per-stage` to `10`. Candidates inside a stratum are sorted by `task_name` and sampled with `random.Random(f"{seed}:{bucket}")`, so one seed yields byte-identical output. A stratum quota the dataset cannot satisfy raises instead of shrinking the subset. The job imports only the standard library, so it runs under the render node's system `python3`.

The output directory holds `catalog_600.jsonl`, `stage1_200.jsonl`, `stage2_200.jsonl`, `stage3_200.jsonl`, `eval_ds_flash_30.jsonl`, and `subset_600_summary.json`. Each of the three stage files contains 200 tasks. The evaluation file contains 10 per stage. The manifest rows retain the catalog's task schema for `python -m robots.rl.rollout --tasks-jsonl` and RLinf's `examples/agent/rpent/prepare_tasks.py --robopaint-catalog`. Run the latter with `--split train` in the subset's RLinf output directory and name the resulting file `train_600.jsonl`.

The v2 Stage 1 quotas are `33 / 27 / 35 / 35 / 38 / 32` for `1A`–`1F`, with 17 single glyphs and 15 project word references in `1F`. Stage 2 includes 80 procedural references, 100 Twemoji, and 20 project wordmarks on plain paper. Stage 3 includes 70 artworks, 70 landmarks, and 60 natural wonders or still lifes. At most 17 landmarks use the skyline exception. The 30-task evaluation draws from these same 600 tasks.

To run the released v2 evaluation from the same dataset root, pass `--tasks-jsonl "$ROBOPAINT_DATASET_ROOT/eval_ds_flash_30.jsonl"` to `robots.rl.rollout`. The v2 ds-flash run uses three warm workers, a 16-action call limit, 32 native steps, and 60 model turns.

The historical v1 manifests have the digests below. Their Stage 2 quota is 100 procedural and 100 Twemoji, and their Stage 3 quota is 80 landscapes, 60 architecture references, and 60 still lifes.

| Manifest | Tasks | SHA-256 |
| :--- | ---: | :--- |
| `catalog_600.jsonl` | 600 | `aca1b5f261711ff1ce213e2ed9c82bab250461e4a85344ad4ec61fdc4216b5c3` |
| `eval_ds_flash_30.jsonl` | 30 | `8e8a635adb39717d67f89333ddd0898cfc459347c9d3a11c9f5b83381e75a839` |

### Historical 30-Task ds-flash Evaluation (v1)

The v1 baseline used the earlier RoboPaint prompt, `eval_ds_flash_30.jsonl`, and `deepseek-v4.1-flash-1017` on an OpenAI-compatible MaaS endpoint. It used three warm Unity workers behind the router and the frozen `robopaint-v3-10b2b10fa3b1` scorer on a dedicated GPU. The command records the v1 evaluation settings.

```bash
python -m robots.rl.rollout --model-url "$MODEL_URL" --model-name "$MODEL_NAME" \
  --provider openai --sim-url http://127.0.0.1:28567 \
  --tasks-jsonl manifests/robopaint-600/eval_ds_flash_30.jsonl \
  --output-dir runs/ds-flash-30 --concurrency 3 \
  --max-actions-per-call 16 --max-episode-steps 32 --max-turns 40 \
  --max-tokens 16384 --context-window 65536 --context-management dynamic \
  --image-size 512 --no-include-jaw-mm --temperature 0.7 \
  --record-artifacts --save-trajectory --resume \
  --request-timeout-s 900 --max-llm-retries 8 --max-infra-retries 3
```

All 30 v1 tasks produced model completion records. The 26 with a native reward averaged `0.1243` (median `0.1283`, standard deviation `0.0588`, maximum `0.2120`). The mean across all 30 was `0.1077`, counting the three `response_truncated` and one `request_limit` episodes without native results as zero. The all-task means for Stages 1, 2, and 3 were `0.1031`, `0.0835`, and `0.1365`. Five infrastructure errors were rerun through `--resume`, leaving `infra_errors=0`.

The v1 audit identified spatial coordinate error as the largest contributor to low scores. For Stage 3, the reward had a Spearman correlation of `-0.71` with the offset proxy and `+0.64` with mask IoU. Scores above zero spanned `0.0807`, with a `56.7%` weight on the rescaled SigLIP term. Stage 2 reached the 32-batch limit in `20%` of episodes and left the canvas unfinished in `10%`. Stage 3 reached the limit in `0%` of episodes. The archived v1 run used 32 batches for all stages.

### Plan A Worktable Calibration (v2)

On the 4090 D Unity worktable, the native `1024×725` canvas covered X `29.71–63.73 cm` and Y `−33.11–14.85 cm`. X decreases down the image and Y decreases to the right. A second seed shifted the three shared marks by at most `0.448 px` (`0.0210 cm`).

Flange Z of `9.0 cm` produced a fine line. At `6.5–7.0 cm`, complete strokes measured `2.44–2.77 cm` wide. Contact protection triggered when the `6.0 cm` descent reached `6.01 cm`. The v2 prompt uses `6.4–7.0 cm` for wide fills, prescribes `16.0 cm` for travel, and tells the model to recover by lifting vertically `2.0 cm` at the measured X and Y. The scene's `7.8 cm` table-height field is a medium-stroke flange reference.

The prompt asks the model to plan only the next one or two stroke batches each turn and keep its reasoning short.

## Unit Tests

```bash
pytest tests/unit_tests/robots/rl/test_rl_core.py \
       tests/unit_tests/robots/rl/test_sim_pool_multinode.py \
       tests/unit_tests/robots/rl/test_metaworld_episode.py \
       tests/unit_tests/robots/rl/test_maniskill_episode.py \
       tests/unit_tests/robots/robolab/ -v
```

- **Burst-safe `max_concurrent_opens` & RoboPaint CPU affinity**: `SimPoolManager` supports `--max-concurrent-opens` (`max_concurrent_opens` in `serve.py` YAMLs) to bound simultaneous cold-launch RPCs (such as Unity `AgentArk.x86_64` startup waves) without restricting steady-state active sessions, while `_configure_robopaint` defaults `RPENT_WORKER_CPU_CORES=4` so Unity PhysX does not spawn 100+ threads per worker on high-core servers.
