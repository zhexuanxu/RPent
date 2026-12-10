# Real Franka Panda / FR3 + Robotiq 2F-85 Zero-Shot RL Deployment Guide

This guide covers deploying a multi-environment RL-trained RPent VLM policy (e.g., `Qwen3.8-27B` Base / Stage 1 / Stage 2 / Stage 3 checkpoints) **zero-shot** onto physical single-arm (`real_franka`) or dual-arm (`real_dual_franka`) Franka Research 3 / Panda robots equipped with Robotiq 2F-85 (or Franka Hand) parallel-jaw grippers and Intel RealSense RGB-D cameras.

---

## 1. Architecture & 100% Sim-to-Real Contract Parity

`tools/rl/run_real_franka.py` and `robots/rl/envs/real_franka_rpc.py` bridge the RL-v2 `RLToolkit` directly onto RPent's battle-tested hardware RPC servers (`robots.franka.env_server` and `robots.dual_franka.env_server`, supporting both single-node and two-node Ray `RealWorldEnv` deployments):

| Layer | Single-Arm (`real_franka`) | Dual-Arm (`real_dual_franka`) | Simulation RL Counterpart |
| :--- | :--- | :--- | :--- |
| **General Frame** | Active arm `panda_link0` (`+X` forward, `+Y` left, `+Z` up) | **Midpoint of left & right `panda_link0`** (`+X` forward, `+Y` toward left arm, `+Z` up) | `robolab` / `libero` / `robotwin` / `robouniverse` |
| **RPC World Frame Bridge** | `panda_link0` (or `left_base` / `right_base` on a dual rig via `--mode single --active-arm left\|right`) | `DualFrankaEnvServer` internal `right_base` shifted by `-0.5 * T_right_from_left.xyz` (zero double-offset) | Exact centimetre parity (`Centimeters`) |
| **`F_T_EE` & Pad TCP** | Unwraps Franka Desk `F_T_EE` (`[0, 0, 0.1034 m, Rz(-45°)]`) to `panda_link8`, then applies dynamic inner-pad midpoint (`0.145..0.165 m`) | Same per arm; wrist eye-on-hand YAMLs auto-bind to `O_T_EE` or `link8` | Exact match with RoboLab DROID + ManiSkill |
| **Cameras (all RGB-D)** | `third_person` (eye-on-base) + `wrist` (eye-on-hand) | `overview` (eye-on-base) + `left_wrist` + `right_wrist` (eye-on-hand) | Uncropped `640×480` -> `512×384` (`192` tok/img) |
| **Tools** | `view_env`, `segment` (SAM3), `back_project` (MAD filter + 1px erosion), `execute_actions` (`max_actions=4`) | Same with `arm: "left" \| "right"` — **no `finish` tool** | Unified 4-tool RL-v2 schema |
| **SGLang Parsing** | Supports **both** OpenAI `tool_calls` (`--tool-call-parser qwen3_coder`) **and** raw SGLang `<think>` + `<tool_call><function=...>` output | Same (`max_tokens=8192`) | 100% `Qwen35ToolCallParser` parity |

---

## 2. Starting the Services

### 2.1 Start the Hardware RPC Server on the Robot Control PC
You can reuse your existing `robots/dual_franka/config/rig.yaml` (or `robots/franka/config/*.yaml`) directly without duplicating calibration paths:

```bash
export RLINF_NODE_RANK=0
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0

# Dual-arm FR3 rig (also supports single-arm testing via `--mode single --active-arm right|left`!):
python -m robots.dual_franka.env_server \
  --robot-config robots/dual_franka/config/rig.yaml \
  --task-description "real_franka_rl_eval" \
  --transport http --host 127.0.0.1 --port 18081

# Or native single-arm FR3 rig:
python -m robots.franka.env_server \
  --robot-config robots/franka/config/rig.yaml \
  --task-description "real_franka_rl_eval" \
  --transport http --host 127.0.0.1 --port 18081
```

### 2.2 Start SAM3 & SGLang VLM Servers
- **SAM3 Server** (on local GPU or LAN/SSH tunnel):
  ```bash
  export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
  python -m rpent.robots.components.sam3_server \
    --transport http --host 127.0.0.1 --port 44879 --cuda-device 0
  ```
- **SGLang VLM Server** (on multi-GPU H100/A100 server, exposed via LAN or SSH tunnel; works with or without `--tool-call-parser`):
  ```bash
  python -m sglang.launch_server \
    --model-path /path/to/Qwen3.8-27B_or_ckpt \
    --served-model-name Qwen3.8-27B \
    --trust-remote-code --tp-size 2 \
    --context-length 65536 --mamba-full-memory-ratio 0.65 \
    --host 127.0.0.1 --port 30100
  ```

---

## 3. Calibration & Read-Only Live Verification

Before allowing any physical motion, verify SE(3) transforms, `F_T_EE` + Robotiq TCP round-trip, dual-arm midpoint coordinates, and live RGB-D depth streams (connecting with `reset_on_connect=False`, **zero robot motion**):

```bash
# Offline + live read-only RPC check (dual-arm midpoint frame):
python3 tools/rl/verify_real_franka_calib.py \
  --config robots/dual_franka/config/rig.yaml \
  --mode dual \
  --live-env-endpoint http://127.0.0.1:18081

# Read-only first-turn VLM + SAM3 planning check (stops automatically before execute_actions):
python3 tools/rl/run_real_franka.py \
  --config robots/dual_franka/config/rig.yaml \
  --mode dual \
  --env-endpoint http://127.0.0.1:18081 \
  --sam3-endpoint http://127.0.0.1:44879 \
  --model-url http://127.0.0.1:30100/v1 \
  --model-name Qwen3.8-27B-Base \
  --task "pick up the orange cube and place it in the white plate" \
  --observe-only \
  --output-dir runs/verify_observe_only
```

---

## 4. Running Real-Robot Checkpoint Trials (Dual-Arm & Single-Arm)

### 4.1 Dual-Arm Mode (Mount-Midpoint General Frame, 3 Cameras)
```bash
# Supervised mode (--confirm-before-move prints target cm pose & waits for Enter/y):
python3 tools/rl/run_real_franka.py \
  --config robots/dual_franka/config/rig.yaml \
  --mode dual \
  --env-endpoint http://127.0.0.1:18081 \
  --sam3-endpoint http://127.0.0.1:44879 \
  --model-url http://127.0.0.1:30121/v1 \
  --model-name Qwen3.8-27B-Step120 \
  --task "pick up the orange cube and place it in the white plate" \
  --confirm-before-move \
  --output-dir runs/dual_step120_trial01
```

### 4.2 Single-Arm Mode on a Dual-Arm Rig (Active Arm `panda_link0` Frame, Idle Arm Parked)
```bash
python3 tools/rl/run_real_franka.py \
  --config robots/dual_franka/config/rig.yaml \
  --mode single --active-arm right \
  --env-endpoint http://127.0.0.1:18081 \
  --sam3-endpoint http://127.0.0.1:44879 \
  --model-url http://127.0.0.1:30110/v1 \
  --model-name Qwen3.8-27B-Step60 \
  --task "pick up the orange cube and place it in the white plate" \
  --confirm-before-move \
  --output-dir runs/single_right_step60_trial01
```

Add `--no-confirm` once workspace limits and projected coordinates are verified for autonomous execution (type `s` + Enter to record success, `f` + Enter to stop as failure, or press physical E-stop / `Ctrl+C` at any time).
