# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for Phase A (6-env alignment) and Phase C (Sim2Real + Real Franka)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from robots.rl.envs.real_franka_common import (
    RobotiqGeometryConfig,
    compute_dual_franka_coordinates,
    flange_to_tcp_pose,
    parse_relative_transform,
    tcp_to_flange_pose,
)
from robots.rl.envs.registry import ENV_SPECS, get_env_spec
from robots.rl.envs.servo import CartesianServoMixin, ControlConfig, Measurement
from robots.rl.geometry import Coordinates
from robots.rl.perception import RecordedPerception
from robots.rl.sim2real import (
    Sim2RealPerturbationConfig,
    Sim2RealPerturber,
    erode_mask,
    filter_robust_points,
    is_wrist_camera,
)
from robots.rl.toolkit import RLToolkit, episode_tools, render_prompts
from rpent.tools import ToolResult

# ---------------------------------------------------------------------------
# Phase A: Unified Resolutions, Prompts, Servo, and Per-Env Bug Fixes
# ---------------------------------------------------------------------------


def test_unified_registry_resolutions_and_prompts_have_no_finish_or_typos():
    assert get_env_spec("libero").default_image_size == 512
    assert get_env_spec("metaworld").default_image_size == 512
    assert get_env_spec("maniskill").default_image_size == 512
    assert get_env_spec("robotwin").default_image_size == 512
    assert get_env_spec("robodojo").default_image_size == 512
    assert get_env_spec("robolab").default_image_size == 640
    assert get_env_spec("robouniverse").default_image_size == 512
    assert get_env_spec("robopaint").default_image_size == 512
    assert get_env_spec("real_franka").default_image_size == 512
    assert get_env_spec("real_dual_franka").default_image_size == 512

    for env_name, spec in ENV_SPECS.items():
        sys_prompt, _ = render_prompts(env_name, include_jaw_mm=True)
        assert "general frame frame" not in sys_prompt
        assert "image size" not in sys_prompt.lower()
        tools = episode_tools(None, env_name, max_actions=3)
        tool_names = [t.name for t in tools]
        assert "execute_actions" in tool_names
        if spec.action_kind == "painting":
            assert "back_project(mask_id=" not in sys_prompt
            assert "back_project" not in tool_names
            assert "finish" not in tool_names
            assert "submit_painting" in tool_names
        else:
            assert "back_project(mask_id=" in sys_prompt
            assert "back_project" in tool_names
            assert "finish" not in tool_names

    ms_prompt, _ = render_prompts("maniskill")
    assert "state.goal" not in ms_prompt

    rt_prompt, _ = render_prompts("robotwin")
    assert "cyan" not in rt_prompt.lower()
    assert "yellow" not in rt_prompt.lower()

    rd_prompt, _ = render_prompts("robodojo")
    assert "opening >= 0.8" in rd_prompt
    assert "plan_failed" in rd_prompt


def test_servo_set_gripper_does_not_count_step_zero_as_still():
    class _DummyServo(CartesianServoMixin):
        def __init__(self) -> None:
            self._config = ControlConfig(
                opening_tolerance=0.02,
                settle_steps=3,
                max_gripper_steps=15,
            )
            # Steps 0, 1, 2 stay at 1.0 (2 stagnant steps AFTER step 0), then moves to 0.0 and settles.
            self._openings = [1.0, 1.0, 1.0, 0.6, 0.2, 0.0, 0.0, 0.0, 0.0]
            self._idx = 0
            self.env_steps = 0
            self._max_episode_steps = 100
            self._check_cancelled = lambda: None

        def native_success(self) -> bool:
            return False

        @property
        def ended(self) -> bool:
            return False

        def _measure_native(self) -> Measurement:
            return Measurement(
                xyz=np.zeros(3),
                rotation=np.eye(3),
                opening=self._openings[min(self._idx, len(self._openings) - 1)],
            )

        def _pose_action(self, current, target_xyz, target_rot):
            return np.zeros(7), 0.0, 0.0

        def _step(self, action):
            self._idx += 1
            self.env_steps += 1

    servo = _DummyServo()
    # Two initial stagnant steps (step 1 & 2) followed by actual closing motion:
    # With the old off-by-one bug, step 0 incremented still=1 so 2 stagnant steps
    # tripped still==3 and aborted prematurely with reason='blocked'!
    res = servo._run_set_gripper(0.0)
    assert res.data["status"] == "reached"
    assert servo.env_steps >= 7


def test_robotwin_and_robodojo_and_maniskill_static_contracts():
    from robots.rl.envs.maniskill import (
        TASK_DESCRIPTIONS,
        _panda_hand_wristcam_pose,
    )
    from robots.rl.envs.robodojo import RoboDojoRLPrimitives
    from robots.rl.envs.robotwin import RoboTwinRLPrimitives
    from robots.robodojo.agent_support import _gripper_value

    # RoboTwin default camera upgraded to Large_D435 in robots/robotwin/env_server.py
    repo_root = Path(__file__).resolve().parents[4]
    rt_server_src = (repo_root / "robots/robotwin/env_server.py").read_text()
    assert 'camera_type: str = "Large_D435"' in rt_server_src
    assert "native_task_config.camera.head_camera_type = camera_type" in rt_server_src
    assert "native_task_config.camera.wrist_camera_type = camera_type" in rt_server_src

    # RoboTwin & RoboDojo aspect display shapes (640x480 -> 512x384)
    rt_dummy = object.__new__(RoboTwinRLPrimitives)
    rt_dummy.display_size = 512
    assert rt_dummy._display_shape((480, 640)) == (384, 512)
    rd_dummy = object.__new__(RoboDojoRLPrimitives)
    rd_dummy.display_size = 512
    assert rd_dummy._display_shape((480, 640)) == (384, 512)
    assert RoboDojoRLPrimitives.defer_unrecorded_capture is True

    # RoboDojo gripper epsilon tolerance
    assert _gripper_value(1.0) == pytest.approx(1.0)
    assert _gripper_value(0.0) == pytest.approx(0.0)

    # ManiSkill 5 hidden-goal tasks describe green target sphere
    for task_id in (
        "PickCube-v1",
        "PickCubeSO100-v1",
        "PickCubeWidowXAI-v1",
        "PickSingleYCB-v1",
        "TwoRobotPickCube-v1",
    ):
        assert "green target sphere" in TASK_DESCRIPTIONS[task_id].lower()

    # Exact panda_v3 wristcam pose transform is orthonormal SE(3) (when sapien is available)
    try:
        import sapien  # noqa: F401
    except ImportError:
        sapien = None
    if sapien is not None:
        pose = _panda_hand_wristcam_pose()
        assert len(pose.p) == 3 and len(pose.q) == 4
        assert np.linalg.norm(pose.q) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Phase C.1: Sim2Real Perturbation Suite & Action Hooks
# ---------------------------------------------------------------------------


def test_sim2real_perturber_determinism_wrist_cutoff_and_mad_filter():
    from dataclasses import replace

    cfg = replace(Sim2RealPerturbationConfig.stage3_default(), perturb_prob=1.0)
    p1 = Sim2RealPerturber(cfg, episode_seed=42)
    p2 = Sim2RealPerturber(cfg, episode_seed=42)

    h, w = 64, 64
    rgb = np.full((h, w, 3), 140, dtype=np.uint8)
    # Build synthetic world points at Z = 0.08 m (inside 12cm blind zone) on top half
    # and Z = 0.45 m on bottom half, with identity cam2world.
    world = np.zeros((h, w, 3), dtype=np.float32)
    world[:32, :, 2] = 0.08
    world[32:, :, 2] = 0.45
    cal = {"extrinsic_cam2world": np.eye(4).tolist()}

    rgb_a, world_a, _ = p1.perturb_capture("wrist_cam", rgb, world, cal, step_idx=0)
    rgb_b, world_b, _ = p2.perturb_capture("wrist_cam", rgb, world, cal, step_idx=0)
    np.testing.assert_array_equal(rgb_a, rgb)
    np.testing.assert_array_equal(rgb_a, rgb_b)
    np.testing.assert_array_equal(np.isnan(world_a), np.isnan(world_b))
    finite = np.isfinite(world_a)
    np.testing.assert_allclose(world_a[finite], world_b[finite], atol=1e-6)

    # Top half (<12 cm) MUST be entirely NaN on wrist camera, bottom half survives!
    assert is_wrist_camera("wrist_cam")
    assert not is_wrist_camera("third_person")
    assert np.all(np.isnan(world_a[:32, :, :]))
    assert np.isfinite(world_a[32:, :, 2]).mean() > 0.99

    # Overview camera does NOT apply wrist 12 cm cutoff
    _, world_ext, _ = p1.perturb_capture("third_person", rgb, world, cal, step_idx=0)
    assert np.isfinite(world_ext[:32, :, 2]).mean() > 0.99

    # World 3D bias stays constant within episode/across steps, differs across episodes
    p3 = Sim2RealPerturber(cfg, episode_seed=99)
    np.testing.assert_allclose(
        p1._world_bias_m("third_person"),
        p2._world_bias_m("third_person"),
    )
    assert not np.allclose(
        p1._world_bias_m("third_person"),
        p3._world_bias_m("third_person"),
    )
    _, world_ext_step2, _ = p1.perturb_capture(
        "third_person", rgb, world, cal, step_idx=2
    )
    np.testing.assert_allclose(world_ext_step2, world_ext, atol=1e-6)

    # Robust MAD point filter strips flying-pixel spikes while preserving clean cluster
    clean = np.random.default_rng(0).normal(
        loc=[0.5, 0.1, 0.2], scale=0.004, size=(40, 3)
    )
    spikes = np.array([[0.5, 0.1, 2.5], [0.5, 0.1, -1.0], [3.0, 0.1, 0.2]])
    filtered = filter_robust_points(np.vstack([clean, spikes]), mad_sigma=3.5)
    assert len(filtered) == 40
    assert np.max(np.abs(filtered[:, 2] - 0.2)) < 0.03

    # Mask erosion removes 1px perimeter and falls back on tiny masks
    big_mask = np.zeros((20, 20), dtype=bool)
    big_mask[4:16, 4:16] = True
    eroded = erode_mask(big_mask, pixels=1)
    assert eroded.sum() < big_mask.sum()
    tiny_mask = np.zeros((10, 10), dtype=bool)
    tiny_mask[4:6, 4:6] = True
    assert np.array_equal(erode_mask(tiny_mask, pixels=1), tiny_mask)


def test_stage3_sim2real_clean_mix_asymmetric_bias_and_no_wrist_halving():
    cfg = Sim2RealPerturbationConfig.stage3_default()
    assert cfg.enabled is True
    assert cfg.perturb_prob == pytest.approx(0.50)
    assert cfg.photometric_jitter == 0.0
    assert cfg.rgb_noise_std == 0.0
    assert cfg.blur_prob == 0.0
    assert cfg.jpeg_quality_max == 0
    assert cfg.depth_noise_a_m == 0.0
    assert cfg.depth_noise_b_m == 0.0
    assert cfg.edge_dropout_prob == 0.0
    assert cfg.specular_hole_ratio == 0.0
    assert cfg.tcp_residual_m == 0.0
    assert cfg.gripper_contact_delay_prob == 0.0
    assert cfg.wrist_min_depth_m == pytest.approx(0.12)

    # 1) Group/episode-level 50/50 clean-vs-perturbed split across 200 seeds.
    perturbed_seeds = []
    clean_seeds = []
    for seed in range(200):
        p = Sim2RealPerturber(cfg, episode_seed=seed)
        if p.episode_perturbed:
            perturbed_seeds.append(seed)
        else:
            clean_seeds.append(seed)
    frac = len(perturbed_seeds) / 200.0
    assert 0.38 <= frac <= 0.62
    assert clean_seeds and perturbed_seeds

    rgb = np.full((16, 16, 3), 123, dtype=np.uint8)
    depth = np.full((16, 16), 0.50, dtype=np.float32)
    depth[:4, :4] = 0.08  # <12 cm near-field
    cal = {"extrinsic_cam2world": np.eye(4).tolist()}

    # 2) Clean group MUST stay 100% untouched (including wrist <12 cm depth!).
    p_clean = Sim2RealPerturber(cfg, episode_seed=clean_seeds[0])
    rgb_c, depth_c, cal_c = p_clean.perturb_capture("wrist", rgb, depth, cal, step_idx=0)
    np.testing.assert_array_equal(rgb_c, rgb)
    np.testing.assert_array_equal(depth_c, depth)
    assert cal_c == cal

    # 3) Perturbed groups: asymmetric ext vs wrist bounds, RGB untouched, no-wrist halved.
    for seed in perturbed_seeds[:25]:
        p_wrist = Sim2RealPerturber(cfg, episode_seed=seed, has_wrist_camera=True)
        rgb_e, depth_e, cal_e = p_wrist.perturb_capture(
            "third_person", rgb, depth, cal, step_idx=0
        )
        np.testing.assert_array_equal(rgb_e, rgb)
        np.testing.assert_array_equal(depth_e, depth)
        ext_delta = np.asarray(cal_e["extrinsic_cam2world"], dtype=np.float64)[:3, 3]
        ext_xy = float(np.hypot(ext_delta[0], ext_delta[1]))
        assert 0.008 - 1e-9 <= ext_xy <= 0.020 + 1e-9
        assert abs(float(ext_delta[2])) <= 0.010 + 1e-9

        rgb_w, depth_w, cal_w = p_wrist.perturb_capture(
            "wrist", rgb, depth, cal, step_idx=0
        )
        np.testing.assert_array_equal(rgb_w, rgb)
        assert np.all(np.isnan(depth_w[:4, :4]))
        assert np.all(np.isfinite(depth_w[4:, :]))
        wrist_delta = np.asarray(cal_w["extrinsic_cam2world"], dtype=np.float64)[:3, 3]
        wrist_xy = float(np.hypot(wrist_delta[0], wrist_delta[1]))
        assert 0.002 - 1e-9 <= wrist_xy <= 0.008 + 1e-9
        assert abs(float(wrist_delta[2])) <= 0.005 + 1e-9

        # External-only episode (no wrist camera): external bias halved.
        _, _, cal_nowrist = p_wrist.perturb_capture(
            "base_camera", rgb, depth, cal, step_idx=0, has_wrist_camera=False
        )
        nw_delta = np.asarray(cal_nowrist["extrinsic_cam2world"], dtype=np.float64)[:3, 3]
        nw_xy = float(np.hypot(nw_delta[0], nw_delta[1]))
        assert 0.004 - 1e-9 <= nw_xy <= 0.010 + 1e-9
        assert abs(float(nw_delta[2])) <= 0.005 + 1e-9


def test_worker_sim2real_seed_includes_robouniverse_case_and_group_fairness():
    from robots.rl.pool.worker import _sim2real_seed_for_request

    task_a = {"task_name": "franka:pick", "case": "case_0001"}
    task_b = {"task_name": "franka:pick", "case": "case_0002"}
    # Identical GRPO group rollouts get identical seed (fair group advantage).
    assert _sim2real_seed_for_request("robouniverse", task_a) == _sim2real_seed_for_request(
        "robouniverse", dict(task_a)
    )
    # Distinct RoboUniverse cases in the same skill family MUST get distinct seeds.
    assert _sim2real_seed_for_request("robouniverse", task_a) != _sim2real_seed_for_request(
        "robouniverse", task_b
    )
    # Optional per-epoch group seed refreshes bias while keeping group fairness.
    s_ep1 = _sim2real_seed_for_request(
        "robouniverse", task_a, {"sim2real_group_seed": 1}
    )
    s_ep2 = _sim2real_seed_for_request(
        "robouniverse", task_a, {"sim2real_group_seed": 2}
    )
    assert s_ep1 != s_ep2


def test_toolkit_sim2real_tcp_residual_and_gripper_delay_hooks(monkeypatch):
    recorded_moves: list[list[float]] = []

    class _FakeEnv:
        terminated = False
        truncated = False

        def get_task_language(self) -> str:
            return "Sim2Real test"

    class _FakePrimitives(RecordedPerception):
        cameras = ("agentview", "wrist")

        def __init__(self, *, env, sam3_client, state, check_cancelled, **kwargs):
            self._init_perception(
                env=env,
                sam3_client=sam3_client,
                state=state,
                check_cancelled=check_cancelled,
                max_episode_steps=100,
            )
            self.coordinates = Coordinates(
                origin=np.zeros(3), rotation=np.eye(3), table_height_m=0.0, version=0
            )

        def native_success(self) -> bool:
            return False

        @property
        def ended(self) -> bool:
            return False

        def robot_state(self) -> dict[str, Any]:
            return {
                "pose": {"xyz": [0.4, 0.0, 0.2], "orientation_rpy": [3.14, 0.0, 0.0]},
                "opening": 0.5,
                "env_steps": self.env_steps,
            }

        def capture(self, camera: str):
            return (
                np.full((64, 64, 3), 100, dtype=np.uint8),
                np.ones((64, 64, 3), dtype=np.float32),
                {"height": 64, "width": 64},
            )

        def move_to(self, xyz=None, orientation_rpy=None):
            recorded_moves.append(list(xyz))
            self.env_steps += 1
            return ToolResult(data={"status": "reached", "env_steps": 1})

        def set_gripper(self, opening: float):
            self.env_steps += 1
            return ToolResult(data={"status": "ok", "env_steps": 1})

    monkeypatch.setattr("robots.rl.toolkit.primitive_owner", lambda _: _FakePrimitives)

    cfg = Sim2RealPerturbationConfig(
        enabled=True,
        tcp_residual_m=0.003,
        gripper_contact_delay_prob=1.0,
    )
    tk = RLToolkit(
        runtime_kwargs={"env": _FakeEnv(), "sam3_client": None},
        environment="libero",
        sim2real=cfg,
        sim2real_seed=7,
    )
    # 3-item batch: move_to -> close gripper (injected partial/opening_differs) -> lift!
    # Crucially, injected opening_differs MUST NOT stop the subsequent lift action.
    res = tk.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "move_to", "xyz": [40.0, 0.0, 20.0]},
                {"action": "set_gripper", "opening": 0.0},
                {"action": "move_to", "xyz": [40.0, 0.0, 35.0]},
            ]
        },
    )
    assert res.data["status"] == "completed"
    assert res.data["executed_count"] == 3
    assert res.data["results"][1]["status"] == "partial"
    assert res.data["results"][1]["reason"] == "opening_differs"
    # Verify TCP residual was applied cleanly within +/- 3 mm
    assert len(recorded_moves) == 2
    diff = np.abs(np.array(recorded_moves[0]) - np.array([0.40, 0.0, 0.20]))
    assert np.any(diff > 1e-6) and np.all(diff <= 0.003 + 1e-9)


# ---------------------------------------------------------------------------
# Phase C.2: Real Franka Single-Arm & Dual-Arm Adapters + Config Verifier
# ---------------------------------------------------------------------------


def test_robotiq_geometry_and_dual_franka_coordinates():
    cfg = RobotiqGeometryConfig(gripper_mode="continuous")
    assert cfg.pad_offset_in_flange(0.0)[2] > cfg.pad_offset_in_flange(1.0)[2]
    flange_mat = np.eye(4, dtype=np.float64)
    flange_mat[:3, :3] = np.diag([1.0, -1.0, -1.0])
    flange_mat[:3, 3] = [0.45, 0.05, 0.35]
    tcp_xyz, tcp_rot = flange_to_tcp_pose(flange_mat, 0.4, cfg)
    back_mat = tcp_to_flange_pose(tcp_xyz, tcp_rot, 0.4, cfg)
    np.testing.assert_allclose(back_mat, flange_mat, atol=1e-7)

    # Dual-arm mount-midpoint Coordinates from T_right_from_left
    t_rl = parse_relative_transform(
        {"xyz": [0.0, 0.80, 0.0], "quat_xyzw": [0, 0, 0, 1]}
    )
    coords = compute_dual_franka_coordinates(t_rl, table_height_in_right_base_m=0.02)
    left_gen = coords.points(t_rl[:3, 3])
    right_gen = coords.points(np.zeros(3))
    np.testing.assert_allclose(left_gen, [0.0, 0.40, 0.0], atol=1e-6)
    np.testing.assert_allclose(right_gen, [0.0, -0.40, 0.0], atol=1e-6)
    assert coords.table_height_m == pytest.approx(0.02)


def test_real_franka_single_and_dual_mock_end_to_end():
    from tools.rl.run_real_franka import (
        build_toolkit_from_config,
    )
    from tools.rl.verify_real_franka_calib import verify_config

    repo_root = Path(__file__).resolve().parents[4]
    single_cfg = yaml.safe_load(
        (repo_root / "robots/rl/configs/real_franka_single.example.yaml").read_text()
    )
    dual_cfg = yaml.safe_load(
        (repo_root / "robots/rl/configs/real_franka_dual.example.yaml").read_text()
    )

    assert verify_config(single_cfg, skip_missing_files=True)["ok"] is True
    assert verify_config(dual_cfg, skip_missing_files=True)["ok"] is True

    # Single-arm continuous + confirm rejection + operator completion
    reject_calls = []

    def _reject_move(label, cur, tgt, rpy):
        reject_calls.append(label)
        return False

    tk_single = build_toolkit_from_config(
        single_cfg, task="pick red block", dry_run=True, confirm_override=False
    )
    init = tk_single.initial_observation()
    assert [img["camera"] for img in init.data["images"]] == ["third_person", "wrist"]
    assert init.data["images"][0]["size"] == [384, 512]
    assert "jaw_mm" in init.data["state"]

    # Binary gripper mode returns partial/binary_gripper for intermediate opening
    single_binary_cfg = {
        **single_cfg,
        "robotiq": {**single_cfg["robotiq"], "gripper_mode": "binary"},
    }
    tk_bin = build_toolkit_from_config(
        single_binary_cfg, task="binary test", dry_run=True, confirm_override=False
    )
    bin_res = tk_bin.execute_tool(
        "execute_actions", {"actions": [{"action": "set_gripper", "opening": 0.3}]}
    )
    assert bin_res.data["results"][0]["reason"] == "binary_gripper"

    # Confirm-before-move rejection
    tk_single._primitives._confirm_move_fn = _reject_move
    rej_res = tk_single.execute_tool(
        "execute_actions",
        {"actions": [{"action": "move_to", "xyz": [45.0, 0.0, 25.0]}]},
    )
    assert rej_res.data["results"][0]["reason"] == "operator_rejected"
    assert len(reject_calls) == 1

    # Operator completion terminates episode cleanly
    tk_single._primitives.mark_operator_complete(success=True)
    assert tk_single._primitives.ended is True
    assert tk_single.solved() is True

    # Dual-arm mock E2E: 3 cameras + left/right independent move_to + back_project
    tk_dual = build_toolkit_from_config(
        dual_cfg, task="hand over cube", dry_run=True, confirm_override=False
    )
    dual_init = tk_dual.initial_observation()
    assert [img["camera"] for img in dual_init.data["images"]] == [
        "overview",
        "left_wrist",
        "right_wrist",
    ]
    assert "jaw_mm" in dual_init.data["state"]["left"]
    assert "jaw_mm" in dual_init.data["state"]["right"]
    bp = tk_dual.execute_tool(
        "back_project", {"camera": "left_wrist", "step": 0, "pixel": [192, 256]}
    )
    assert "world_xyz" in bp.data
    mv = tk_dual.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "move_to", "arm": "left", "xyz": [45.0, 35.0, 28.0]},
                {"action": "set_gripper", "arm": "right", "opening": 0.0},
            ]
        },
    )
    assert mv.data["executed_count"] == 2
