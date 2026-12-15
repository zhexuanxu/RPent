# ARX5 real-world RL deployment and troubleshooting

Run a Harness V2 checkpoint on one or both arms of a dual X5 2023 station. This guide follows a red cube from pickup to a blue plate and shows how to trace a missed grasp, rejected move or off-centre placement through the recorded episode.

[Installation and configuration](../../tools/rl/real_arx/README.md) · [Franka deployment](REAL_FRANKA_GUIDE.md)

## 1. Station layout and policy interface

Both modes need two arm services, two SocketCAN interfaces and three RealSense RGB-D cameras on one host. The right service captures all cameras and reads both arm poses.

| Setting | Single arm | Dual arm |
|---|---|---|
| Evaluator | `real_arx`, `--arm right` or `--arm left` | `real_dual_arx`, `--arm dual` |
| General Frame origin | Active arm mount | Midpoint of the two mounts |
| Head and wrist views | `third_person`, `wrist` | `overview`, `left_wrist`, `right_wrist` |
| Actions | `move_to` and `set_gripper` on the selected arm | Each action specifies `arm`. Actions run in sequence without inter-arm collision planning. |
| Default turn limit | 40 | 50 |

Both modes use table axes (+X forward, +Y left, +Z up). The policy commands the grasp tool centre point (TCP) in centimetres and roll, pitch and yaw in radians. Calibration and SDK positions use metres. The confirmation prompt shows the base-relative J6 command, so its XYZ differs from the policy's grasp target.

ARX5 and Franka share the unified V2 episode loop (`run_toolkit_episode`): `view_env` on its own, up to eight parallel `segment` or `back_project` reads per turn (`max_parallel_read_calls=8`), or up to four sequential actions in `execute_actions` (`max_actions_per_call=4`), with `max_output_retries=1`. Both `v2-s80` and `base` inherit the unified V2 decoding defaults (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `seed=None`, `thinking=True`, `max_tokens=8192`) and dynamic history compaction (`context_window=65536`, `compaction_max_tokens=48000`, `keep_messages=10`, `keep_recent_images=4`, `keep_recent_thinking=4`, `preserve_opening_images=True`). The operator judges success.

## 2. Prepare and start the services

### 2.1 Prepare the host and model

Follow the [station setup](../../tools/rl/real_arx/README.md) for Ubuntu 24.04 x86_64, the Python 3.11 evaluator, the Python 3.12 hardware environment, RLinf and the ARX5 SDK. Keep measured values in the local `station.yaml` and evaluator options in `eval.yaml`. The [station](../arx5/config/example.yaml) and [evaluation](configs/real_arx.example.yaml) templates contain examples.

For model trials, use the [SGLang and SAM3 instructions](../../tools/rl/real_franka/README.md) from the Franka setup. The evaluator accepts only `http://127.0.0.1` endpoints. Forward remote services to the control host first. The example uses `Qwen3.8-27B-V2-Stage1-Step80` on port 30122 and SAM3 on 44879.

From the RPent root, define these helpers in each terminal. Adjust `RIG` and the task to match the station.

```bash
export RIG="$HOME/arx5-station"
arx_edge() {
  PYTHONPATH="$PWD:$RIG/RLinf:$RIG/ARX5_beta" "$RIG/edge/bin/python" -m "$@"
}
arx_eval() {
  RPENT_RUNS_DIR="$RIG/runs" "$RIG/eval/bin/python" -m tools.rl.run_real_arx --config "$RIG/eval.yaml" "$@"
}
arx_trial() {
  arx_eval --model v2-s80 --model-url http://127.0.0.1:30122/v1 \
    --sam3-endpoint http://127.0.0.1:44879 \
    --task "Pick up the red cube and place it onto the blue plate." "$@"
}
```

### 2.2 Check configuration and connect the arms

Before starting hardware services, validate both the midpoint and the active mount offline. These commands open no device connections.

```bash
arx_eval --arm dual --check
arx_eval --arm right --check
```

Check that the workspace is clear, an operator has access to the emergency stop and the CAN interfaces match `eval.yaml`. Starting a service connects the SDK and may change motor state. Use the same lock directory for both services. Leave motion disabled for the checks in section 3.

Start the left service in the first terminal.

```bash
arx_edge robots.arx5.env_server --arm left --can-port can1 --port 55283 \
  --lock-dir "$RIG/locks"
```

Start the right service in the second terminal. It loads the camera configuration even for left-arm trials.

```bash
arx_edge robots.arx5.env_server --arm right --can-port can3 --port 59295 \
  --lock-dir "$RIG/locks" --station-config "$RIG/station.yaml"
```

## 3. Check calibration and the first plan

### 3.1 Verify the transforms

Compare the offline output with physical measurements. A small `max_roundtrip_error_m` means the J6-to-TCP transform and its inverse agree. A wrong physical offset can still pass this check.

| Check | Expected result |
|---|---|
| `mounts_general_m`, `spacing_m`, `origin_m` | The mounts are more than 0.1 m apart, the left mount has higher Y, and the spacing matches the rig. `table_height_m` is the table height relative to the selected origin. |
| `parent_from_camera` | The head transform maps optical coordinates to the table. Each wrist maps to its own J6. Compose `table_from_base @ base_from_j6 @ j6_from_camera` for the wrist view. |
| `j6_to_tcp_m`, `jaw_axis_j6` | Measure the finger midpoint and closing direction at several openings. ARX5 uses a fixed offset for the grasp TCP only. The reported opening is a fraction of motor travel. |

### 3.2 Inspect an RGB-D capture

In a third terminal, record all three views without a model.

```bash
arx_eval --arm dual --observe-only
```

Open the newest directory under `$RIG/runs`. Check `station_check.json`, `observation.json`, the images and `<camera>_calibration.json/00.json` against the installed cameras. Check serials in `station.yaml` and verify the view assignments, dimensions and intrinsics.

1. Measure at least three non-collinear marks near the centre and edges of the table. Read `array[row, col]` from `<camera>_world.npz/00.npz` away from holes and edges. Convert table points to policy centimetres with `100 * (point_m - origin_m)`.
2. If the head view shows a similar XY error at every mark, check the head extrinsics in the local `station.yaml`. Applying a correction already included in an imported transform doubles the offset. After recalibration, measure the residual again before reusing an old offset. The object centre and placement checks use the new point cloud.
3. Compare a fixed mark at several stationary wrist orientations. If the error rotates with the wrist, check the camera assignment, transform direction and J6 reference.

Depth arrives in metres. The default `depth_range_m` keeps 0.05–5 m, rejecting saturation at 6.5535 m and 65.535 m. On the first observation, any selected view below 15% valid depth triggers another capture after 0.35 s, up to four captures total. A final ratio below 5% stops the run. Check `capture_attempts` and `depth_valid_ratio`.

### 3.3 Inspect the first proposed action

```bash
arx_trial --arm right --observe-only
```

With a model URL, `--observe-only` allows perception calls and stops before the first action batch. In `conversation.json`, compare the cube and plate masks, `world_xyz`, `top_z_cm` and the proposed TCP pose. Check the physical clearance above the object and the plate rim.

## 4. Run a trial and reset

Restart each participating arm service with `--enable-motion`. Add `--enable-joint-home` if you plan to preview or execute a joint reset. For a single-arm trial, leave the other service running. Use per-command confirmation for the first trial.

```bash
arx_trial --arm right --confirm
```

- **Command confirmation.** At `[CONFIRM ARX5]`, Enter executes the displayed command and `n` cancels the trial. At `[Operator]`, Enter continues, `s` records success and `f` records failure. With `--no-confirm`, type `s` or `f` followed by Enter in the terminal.
- **Result.** Check `success` and `stop_reason` in `outcome.json`. The policy can start another pickup if the operator has yet to mark success. `Ctrl+C` during the episode records `keyboard_interrupt` as unsuccessful.
- **Other arms and checkpoints.** Use `--arm left` or `--arm dual` with a task and workspace suitable for those arms. For `Qwen3.8-27B-Base`, change the helper to `--model base` and the matching model URL, for example port 30100.

To preview a return to the measured `home_joints_rad`, use the reset tool separately.

```bash
arx_edge robots.arx5.reset --config "$RIG/station.yaml" --arm right
```

For two arms use `--arm both` on the reset tool. Inspect the grasp and path before adding `--execute`. The reset opens the gripper before moving home. A policy return to the starting TCP pose can end at different joint angles.

## 5. Troubleshoot a recorded trial

Match the action and result in `conversation.json` to the same step in `states.json`, the camera images and `run.log`. Compare a requested TCP with measured feedback in the same frame. A small tracking error can coexist with a large error in the target itself.

### 5.1 Perception and placement

| Symptom | Evidence or cause | Current handling and operator check |
|---|---|---|
| The cube is offset along X | The oblique head view includes the front wall. Its points pull the visible median toward the camera. | For a cube, `segment` and `back_project` report the per-axis median of the visible points. Check a second view and the reference marks before changing global calibration. |
| `not_found` or `geometry_warning` | Check the task colour, segmentation mask and `mask_edges`. `right` denotes the right edge of the selected image. | Edge contact or less than 50% valid mask depth adds a warning. Inspect a second view or move the target fully into view before retrying. |
| The cube lands near the plate rim | Cropping makes the visible median shift inward. In one replay the head estimate changed from (21.23, 17.24) to (16.90, 13.71) cm. The wrist estimate was (17.46, 13.38) cm. | For an unfiltered shallow dish mask, `center_method` reports `circular_rim` when the visible arc and nearby floor support a circle fit. Only XY changes. If the fit fails, the visible median remains. Use these coordinates only for that scene. |
| The requested descent is too deep | The plate surface and the TCP differ by the distance from the fingers to the bottom of the load. | For a verified top-down grasp, the evaluator estimates this distance from the exposed pickup surface. It raises a low target to the receiving surface plus that distance and 4 mm of clearance. Look for `placement_z_adjusted`. |
| `placement_depth_unverified` | Check `pickup_m` and `placement_m` in the log, the approach angle, grip stability and XY alignment. | The batch stops before descent if verification fails or the required increase exceeds 3 cm. For a target within 8 mm of a cropped dish’s fitted centre, the evaluator can compare a visible patch within 2 cm of the target in the initial and current frames. The heights must agree within 4 mm. Inspect both surfaces before replanning. |

### 5.2 Motion and recovery

| Symptom | Evidence or cause | Current handling and operator check |
|---|---|---|
| `ik_rejected` above the cube | A high hover can be unreachable even when the grasp is reachable. Check the rejected path segment. | For a downward approach with open jaws with a reliable matching head mask, the evaluator previews lower targets 7, 6 and 5 cm above the top. The first feasible pose is a suggestion. A new request still needs path preview and any configured confirmation. IK does not check obstacle clearance. |
| The wrist stays tilted on retry | The retry supplied XYZ alone after a successful hover preview. | With matching observation and control token, a retry within 8 mm in XY and Z can reuse the suggested orientation (`hover_orientation_restored`). If `approach_orientation_missing` appears, specify the full pose. |
| The wrist turns nearly 180° or barely turns | Parallel jaws allow two equivalent finger orientations. In one transport replay, selecting the nearer pose reduced a requested 178.93° turn to 1.80°. | `parallel_jaw_flip` identifies the alternative. Only open jaws can try the other branch after IK rejection. Confirmed transport uses the preferred pose and preserves deliberate in-place turns. Set `parallel_jaw_symmetry: false` for direction-sensitive loads. |
| Return translation and rotation happen separately | An XYZ-only waypoint normally retains the current orientation. | With the jaws open, the start, current and target TCP positions must all be at least 10 cm above the table. If the target is at least 2 cm closer to the start and within 4 cm of it, `start_orientation_restored` combines both in one move. From 4 to 8 cm it tries restoration only after IK rejection. An explicit orientation takes priority. |
| Closing returns `partial` with `blocked` | The gripper stopped before full closure. | Check the wrist image, opening and object movement during lift. Stationary contact alone cannot establish a successful grasp. |
| `not_reached` despite a small error | The controller timed out after sending a move. | Eligible travel moves use stationary feedback before and after acknowledgement without resending the move. Look for `completed_within_tolerance`. Loaded descents keep their normal checks. |
| `execution_unknown` or the controller is unavailable | Command completion cannot be established. | Further motion is disabled. Inspect the controller, arm and load before deciding how to recover. Avoid replaying the last command blindly. |

See the [operating limits and retry conditions](../../tools/rl/real_arx/README.md#grasp-orientation-and-inverse-kinematics) for the exact thresholds. For `response_truncated` or a missing `ninja` executable, check the response budget and [model server environment](../../tools/rl/real_franka/README.md).
