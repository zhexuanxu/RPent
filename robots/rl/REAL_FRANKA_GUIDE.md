# Real Franka Panda / FR3 + Robotiq 2F-85 Zero-Shot RL Deployment Guide

This guide covers deploying a multi-environment RL-trained RPent VLM policy (specifically `Qwen3.8-27B` V2 RL checkpoints across Stage 1 / Stage 2 / Stage 3 as well as `Qwen3.8-27B-Base` under the **`rpent-harness-v2`** 3-tier concurrent read workflow and unified `10 / 4 / 4` compaction protocol) **zero-shot** onto physical single-arm (`real_franka`) or dual-arm (`real_dual_franka`) Franka Research 3 / Panda robots equipped with Robotiq 2F-85 (or Franka Hand) parallel-jaw grippers and Intel RealSense D435i RGB-D cameras.

> **Ready-to-use scripts**: Sanitized, parameterized wrappers for SGLang TP=4 serving, non-invasive Ray/SAM3 startup, RPC server lifecycle, safe gripper-first reset, health checks, and evaluation CLI live in [`tools/rl/real_franka/`](../../tools/rl/real_franka/README.md).

---

## 1. Architecture & 100% Sim-to-Real Contract Parity

`tools/rl/run_real_franka.py` and `robots/rl/envs/real_franka_rpc.py` bridge the RL-v2 `RLToolkit` directly onto RPent's battle-tested hardware RPC servers (`robots.franka.env_server` and `robots.dual_franka.env_server`, supporting both single-node and two-node Ray `RealWorldEnv` deployments):

| Layer | Single-Arm (`real_franka`) | Dual-Arm (`real_dual_franka`) | Simulation RL Counterpart (`rpent-harness-v2`) |
| :--- | :--- | :--- | :--- |
| **General Frame** | Active arm `panda_link0` (`+X` forward, `+Y` left, `+Z` up) | **Midpoint of left & right `panda_link0`** (`+X` forward, `+Y` toward left arm, `+Z` up) | `robolab` / `libero` / `robotwin` / `robouniverse` |
| **RPC World Frame Bridge** | `panda_link0` (or `left_base` / `right_base` on a dual rig via `--mode single --active-arm left\|right`) | `DualFrankaEnvServer` internal `right_base` shifted by `-0.5 * T_right_from_left.xyz` (zero double-offset) | Exact centimetre parity (`Centimeters`) |
| **`F_T_EE` & Pad TCP** | Unwraps Franka Desk `F_T_EE` (`[0, 0, 0.1034 m, Rz(-45°)]`) to `panda_link8`, then applies dynamic inner-pad midpoint (`0.145..0.165 m`) | Same per arm; wrist eye-on-hand YAMLs auto-bind to `O_T_EE` or `link8` | Exact match with RoboLab DROID + ManiSkill |
| **Soft-Impedance & `q7` Safety** | Single-pass 6-DoF Slerp `move_pose` (`<= 1.5 cm / 0.055 rad` per step, `>= 80 ms` pacing), `rot_tol=0.15 rad`, commanded pitch-hold, and FR3 `q7` (`±2.8973 rad`) 180° parallel-jaw symmetry folding | Same per arm; idle arm untouched | Eliminates soft-impedance stall & `joint_velocity_violation` |
| **Cameras (all RGB-D)** | `third_person` (eye-on-base) + `wrist` (eye-on-hand) | `overview` (eye-on-base) + `left_wrist` + `right_wrist` (eye-on-hand) | Uncropped `640×480` → `512×384` (`192` tok/img) |
| **Tools & 3-Tier Workflow** | `view_env` (exclusive), `segment` (SAM3) + `back_project` (`real_robot_filter()` MAD `3.5σ` + 1px erosion; up to `8` read calls/turn via `execute_readonly_batch`), `execute_actions` (`max_actions=4`, exclusive) | Same with `arm: "left" \| "right"` — **no `finish` tool** | Exact `rpent-harness-v2` 4-tool RL schema (`max_parallel_read_calls=8`, `max_turns=40` single / `50` dual) |
| **SGLang Parsing & Budgets** | Supports OpenAI `tool_calls` (`--tool-call-parser qwen3_coder`) **and** raw `<think>` + `<tool_call><function=...>` fallback; unified sampling (`T=1.0, top_p=0.95, top_k=20, seed=null`), dynamic compaction (`48k/65k`, `keep=10/4/4`), CLI `--max-response-tokens 8192`, `600s` HTTP timeout | Same | 100% `rollout.py` & `Qwen35ToolCallParser` parity |

> **Important branch isolation note**: Checkpoints trained under the earlier single-tool `harness-v2-rl` workflow (e.g. legacy 120-step) should be evaluated from the `harness-v2-rl` branch (or with `--max-parallel-read-calls 1`), whereas checkpoints trained under `rpent-harness-v2` (e.g. `Qwen3.8-27B-V2-Stage1-Step80`+) should be evaluated with the default `--max-parallel-read-calls 8` on this branch.

---

## 2. Starting the Services

### 2.1 Serve a V2 Checkpoint (or Base) via SGLang TP=4 (GPU Server)

On an 80 GB A100/A800/H100 server, serve a V2 RL checkpoint (and optionally `Qwen3.8-27B-Base`) at **TP=4** with **`--context-length 98304`** (96k ensures a full 48k compacted history + 8192-token per-turn response with headroom never hits context-length rejection):

```bash
# GPUs 4-7 -> Port 30122: Qwen3.8-27B-V2-Stage1-Step80 (actor/hf_checkpoint)
bash tools/rl/real_franka/launch_sglang_tp4.sh \
  --python /opt/venv/reason/bin/python \
  --model-path /path/to/Qwen3.8-27B-V2-Stage1-Step80 \
  --model-name Qwen3.8-27B-V2-Stage1-Step80 \
  --gpus 4,5,6,7 --port 30122 --dist-port 31122

# (Optional) GPUs 0-3 -> Port 30100: Qwen3.8-27B-Base
bash tools/rl/real_franka/launch_sglang_tp4.sh \
  --python /opt/venv/reason/bin/python \
  --model-path /path/to/Qwen3.8-27B \
  --model-name Qwen3.8-27B-Base \
  --gpus 0,1,2,3 --port 30100 --dist-port 31100
```

Forward the port(s) directly from the robot control PC over SSH (authorize the robot PC's `~/.ssh/id_ed25519.pub` on the GPU server so no laptop relay is needed):

```bash
nohup ssh -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -N -L 127.0.0.1:30122:127.0.0.1:30122 <GPU_HOST> \
  > /tmp/vlm_tunnel.log 2>&1 < /dev/null &
```

### 2.2 Start Ray, SAM3 & Hardware RPC Server (Robot Control PC)

1. **Local Ray Head (`6379`) + SAM3 Server (`44879`)** (non-invasive: skips any service already listening):
   ```bash
   export RPENT_PYTHON_BIN=/path/to/.venv-dual-franka-real/bin/python
   export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
   bash tools/rl/real_franka/start_base_services.sh
   ```
2. **Hardware RPC `env_server` (`18081`)** (ensure workspace is clear, both FR3 arms are unlocked with FCI enabled, and no other dashboard task is controlling the arms; always keep `1 kHz` FCI control on the wired control NIC):
   ```bash
   export RPENT_RIG_YAML=/path/to/verified_rig.yaml
   bash tools/rl/real_franka/start_env_server.sh
   bash tools/rl/real_franka/check_status.sh
   ```
   *(For a native single-arm rig, set `RPENT_ENV_SERVER_MODULE=robots.franka.env_server`.)*

---

## 3. Calibration & Read-Only Live Verification

Before allowing any physical motion, verify SE(3) transforms, `F_T_EE` + Robotiq TCP round-trip, dual-arm midpoint coordinates, and live RGB-D depth streams (connects with `reset_on_connect=False`, **zero robot motion**):

```bash
# Offline + live read-only RPC check (dual-arm midpoint frame):
python3 tools/rl/verify_real_franka_calib.py \
  --config /path/to/verified_rig.yaml \
  --mode dual \
  --live-env-endpoint http://127.0.0.1:18081

# Read-only first-turn VLM + SAM3 planning check (stops automatically before execute_actions):
bash tools/rl/real_franka/run_eval.sh \
  --model v2-s80 --arm right --observe-only \
  --config /path/to/rl_single_right.yaml \
  --task "Pick up the red cube and place it onto the white plate."
```

---

## 4. Running Real-Robot Checkpoint Trials (Single-Arm & Dual-Arm)

```bash
# 1) V2 Stage 1 Step 80 checkpoint (single right arm, 3-tier parallel=8, 8192 tok/turn, max_turns=40)
bash tools/rl/real_franka/run_eval.sh \
  --model v2-s80 --arm right --reset \
  --config /path/to/rl_single_right.yaml \
  --task "Pick up the red cube and place it onto the white plate."

# 2) Single left arm
bash tools/rl/real_franka/run_eval.sh \
  --model v2-s80 --arm left --reset \
  --config /path/to/rl_single_left.yaml \
  --task "Pick up the red cube and place it onto the white plate."

# 3) Dual-arm mode (mount-midpoint General Frame, 3 cameras; pass --confirm on first trial)
bash tools/rl/real_franka/run_eval.sh \
  --model v2-s80 --arm dual --reset --confirm \
  --config /path/to/rl_dual.yaml \
  --task "Hand over the cube from the right arm to the left arm."

# 4) Qwen3.8-27B Base model (unified 8192 tok/turn default; override with --max-response-tokens if needed)
bash tools/rl/real_franka/run_eval.sh \
  --model base --arm right --reset \
  --config /path/to/rl_single_right.yaml \
  --task "Pick up the red cube and place it onto the white plate."
```

- **Operator controls (autonomous `--no-confirm` mode)**: Type `s` + Enter to mark success and stop cleanly, `f` + Enter to mark failure and stop, or press `Ctrl+C` / physical E-stop at any time.
- **Safe reset between trials**: Always use `bash tools/rl/real_franka/reset_robot.sh [right|left|both]` (or pass `--reset`), which opens Robotiq gripper(s) via direct RS-485 `env.set_gripper_width(0.085)` **before** calling `env.reset()`.

---

## 5. Battle-Tested Real-Robot Pitfalls & Fixes

Every item below was hit and resolved on physical dual-FR3 + Robotiq 2F-85 + 3× RealSense D435i hardware:

| Symptom / Failure | Root Cause | Fix & Operational Guidance |
| :--- | :--- | :--- |
| **SGLang crashes on A100 during CUDA graph capture with `FileNotFoundError: 'ninja'`** | Invoking `/opt/venv/reason/bin/python` directly without adding the venv `bin/` and `/usr/local/cuda/bin` to `PATH` breaks FlashInfer JIT compilation on SM80. | Fixed in `tools/rl/real_franka/launch_sglang_tp4.sh`, which automatically prepends `$(dirname $PYTHON_BIN)` and `/usr/local/cuda/bin` to `PATH`. |
| **`Base` model truncates mid-`<think>` with zero tool calls** | Base `Qwen3.8-27B` reasons much longer than RL-trained checkpoints (`6k–14k` tokens/turn); the unified `8192` budget terminates truncated replies as `response_truncated`. | For apples-to-apples RL comparison keep `--max-response-tokens 8192`; for exploratory Base demos, optionally override with `--max-response-tokens 16384` and `--context-length 98304`. |
| **`libfranka: motion aborted by reflex! ["joint_velocity_violation"]` when commanding `yaw = +90°`** | Right FR3 home sits at `yaw ≈ -94°` with `q7 ≈ +1.56 rad` (mechanical limit `±2.8973 rad`). Driving directly to `yaw = +90°` pushes `q7` toward `+4.63 rad` into the hard stop; unthrottled `move_pose` step increments (`0.14 rad`) also trip reflex limits. | Fixed in `real_franka_common.py` (`resolve_parallel_jaw_orientation` folds 180° around `+Z_tool` into `[-2.8973, +2.8973]` using live `q7`) and `env_server.py` (`move_pose` capped to `<= 1.5 cm / 0.055 rad` per step with `>= 80 ms` pacing). If reflex ever trips, clear error in Franka Desk and run `start_env_server.sh`. |
| **Hover stalls for `16 × 20s = 320s` and aborts descend (`partial: max_steps`)** | Soft rotational impedance (`40 Nm/rad`) with Robotiq + D435i payload has `0.075–0.11 rad` gravity sag; rigid sim tolerance (`0.04 rad`) + 16-iteration outer retry loop deadlocked, and omitted `orientation_rpy` ratcheted pitch droop. | Fixed in `real_franka_rpc.py` & `real_franka.py`: single-pass 6-DoF Slerp `move_pose`, `position_tolerance_m=0.012`, `rotation_tolerance_rad=0.15`, and persistent `_commanded_rot_gen` pitch-hold across waypoints. |
| **`back_project` or `segment` returns a point near the front of a cube** | An oblique view shows the front face, which can pull the visible median toward the camera. | Both tools report the per-axis median of the filtered visible points as `world_xyz`. Check the object from a second view if you need its physical center. |
| **Wrist camera 3D projection off by `17.5 cm` or jumps `4 cm` on yaw rotation** | Outdated wrist eye-on-hand YAML rotated 180° around optical Z, or multiplying `O_T_EE`-calibrated extrinsics by `link8` / fingertip TCP instead of `O_T_EE`. | Always validate all 3 cameras with `tools/rl/verify_real_franka_calib.py --live-env-endpoint ...` before moving; ensure wrist extrinsics use the latest verified `O_T_EE` export. |
| **RealSense depth returns `65.535 m` or `0.065 m` garbage** | Some RealSense pipelines emit `float32` metres containing raw `0xFFFF` (`65.535 m`) invalid sentinels that got double-scaled by `depth_scale=0.001`. | Guarded in `normalize_realsense_depth_m` (`real_franka_common.py`). |
| **`env.reset()` leaves Robotiq gripper closed on the cube** | Resetting an arm in `ResetNeeded` state can reset joints without reopening the RS-485 Robotiq gripper. | Always call `env.set_gripper_width(arm, 0.085)` **before** `env.reset()` (handled automatically by `tools/rl/real_franka/reset_robot.sh`). |
| **SAM3 returns `not_found` for tabletop object** | Prompt wording does not match physical tabletop object color/shape (e.g., `"orange cube"` vs `"red cube"`), or object sits outside `ee_pose_limit_min` (`X < 30 cm`). | Match `--task` object colors to actual tabletop objects and place objects within `X ∈ [32, 58] cm` inside the overhead camera FOV. |
| **`pkill -f env_server` kills your own SSH command (`exit 255`)** | Remote SSH `bash -c "... pkill -f ..."` argv contains the search string. | `start_env_server.sh` filters PIDs via `ps -eo pid,args \| awk ...` matching both module and `--port` — never use `pkill -f`. |
