# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Comprehensive unit tests for Spec v2.0 Phase 1 & Phase 2 fixes in RPent."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.rl.envs.maniskill import ManiSkillRLPrimitives
from robots.rl.envs.robodojo import RoboDojoRLPrimitives
from robots.rl.envs.robolab import RoboLabRLPrimitives
from robots.rl.envs.robopaint import RoboPaintRLPrimitives
from robots.rl.envs.robouniverse import RoboUniverseRLPrimitives
from robots.rl.geometry import Coordinates
from robots.rl.pool.manager import SimPoolManager, _WorkerHandle
from robots.rl.pool.worker import WorkerInfrastructureError
from robots.rl.protocol import (
    EpisodeConversation,
    classify_empty_tool_calls,
    validate_tool_calls_batch,
)
from robots.rl.robouniverse.kinematics import (
    RoboUniverseKinematics,
    _default_config,
    _infer_shared_forward,
)
from robots.rl.robouniverse.runtime import (
    _clamp_fast_render_resolution,
    _collect_rgbd_for_observation,
    _environment_for_kit,
    _remap_isolated_cuda_arg,
    _resolve_intrinsic_K,
    _resolve_live_camera_path,
    _write_rgbd_capture_slot,
)
from robots.rl.sim2real import Sim2RealPerturbationConfig, Sim2RealPerturber
from robots.rl.toolkit import PositionMoveAction, RLToolkit, render_prompts
from robots.robolab.episode_server import RoboLabEpisodeEnvFacade
from tests.unit_tests.robots.rl.test_robouniverse_episode import (
    FakeRoboUniverse,
    _call,
    _host,
)
from tests.unit_tests.robots.robouniverse.test_kinematics import _fixture as _ru_fixture


def _build_rgbd_env(*, robot: str = "franka") -> Any:
    class RgbdEnv(FakeRoboUniverse):
        def __init__(self) -> None:
            super().__init__(robot=robot, verdict="failure")
            self.step_history: list[np.ndarray] = []
            self.probes: list[int] = []
            self.probe_verdict = False

        def step_joints(self, target):
            arr = np.asarray(target, dtype=np.float64).copy()
            self.step_history.append(arr)
            return super().step_joints(arr)

        def get_camera_rgbd(self):
            depth = np.full((24, 32), 1.0, dtype=np.float32)
            K = [[32.0, 0.0, 16.0], [0.0, 32.0, 12.0], [0.0, 0.0, 1.0]]
            c2w = np.eye(4, dtype=np.float64).tolist()
            return {
                cam: {"depth_m": depth, "intrinsic_K": K, "camera_to_world": c2w}
                for cam in ("external", "wrist")
            }

        def probe_success(self):
            self.probes.append(self.observation_step)
            return self.probe_verdict

    return RgbdEnv()


def _conv_from_opened(
    opened: dict[str, Any],
    *,
    max_parallel_read_calls: int = 8,
    max_output_retries: int = 1,
) -> EpisodeConversation:
    return EpisodeConversation(
        system_prompt=opened["system_prompt"],
        user_message=opened["user_message"],
        initial_observation_text=opened["initial_observation"],
        tools=opened["tools"],
        environment=opened["environment"],
        max_output_retries=max_output_retries,
        max_parallel_read_calls=max_parallel_read_calls,
        initial_images=opened.get("images", ()),
        initial_image_cameras=opened.get("image_cameras", ()),
    )


# ---------------------------------------------------------------------------
# Phase 1: [P0-3, P2-2, P2-3, P2-4, P2-5] Schemas, Prompts & Toolkit
# ---------------------------------------------------------------------------


def test_back_project_mask_id_accepts_null_or_matching_camera_step_and_rejects_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Cal:
        arms = ("arm",)
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.array([0.3, 0.0, 0.1]), np.array([np.pi, 0.0, 0.0])

        def opening(self, q, arm):
            return 1.0

    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _m, _q: Cal()),
    )
    mask = np.zeros((24, 32), dtype=bool)
    mask[6:14, 8:18] = True
    seg = SimpleNamespace(found=True, mask=mask, box=None, score=0.9, reason=None)
    env = _build_rgbd_env()
    host, opened = _host(
        env, budget=50, sam3=SimpleNamespace(segment=lambda *a, **k: seg)
    )
    try:
        seg_out = json.loads(
            _call(host, "segment", prompt="cube", camera="external")["text"]
        )
        mid = seg_out["mask_id"]
        # 1. Null / omitted camera and step
        r_null = json.loads(
            _call(host, "back_project", mask_id=mid, camera=None, step=None)["text"]
        )
        assert "world_xyz" in r_null
        # 2. Matching camera and step
        r_match = json.loads(
            _call(host, "back_project", mask_id=mid, camera="external", step=0)["text"]
        )
        np.testing.assert_allclose(r_match["world_xyz"], r_null["world_xyz"])
        # 3. Mismatched camera or step rejected cleanly in perception & protocol validator
        r_bad_cam = json.loads(
            _call(host, "back_project", mask_id=mid, camera="wrist", step=0)["text"]
        )
        assert "error" in r_bad_cam and "belongs to camera" in r_bad_cam["error"]

        conv = _conv_from_opened(opened, max_parallel_read_calls=8)
        conv.known_mask_ids[mid] = (0, "external")
        err_kind, err_msg, parsed, should_retry = conv.validate_or_retry_batch(
            [
                {
                    "id": "call_1",
                    "name": "back_project",
                    "arguments": json.dumps(
                        {"mask_id": mid, "camera": "external", "step": 0}
                    ),
                }
            ]
        )
        assert err_kind is None and err_msg is None and parsed is not None and not should_retry

        err_kind_bad, _, parsed_bad, _ = conv.validate_or_retry_batch(
            [
                {
                    "id": "call_2",
                    "name": "back_project",
                    "arguments": json.dumps(
                        {"mask_id": mid, "camera": "wrist", "step": 0}
                    ),
                }
            ]
        )
        assert err_kind_bad == "tool_arguments" and parsed_bad is None
    finally:
        host.close()


def test_metaworld_position_move_action_tolerates_null_orientation_rpy_only() -> None:
    act = PositionMoveAction.model_validate(
        {"action": "move_to", "xyz": [10.0, 0.0, 15.0], "orientation_rpy": None}
    )
    assert act.orientation_rpy is None
    with pytest.raises(Exception):
        PositionMoveAction.model_validate(
            {
                "action": "move_to",
                "xyz": [10.0, 0.0, 15.0],
                "orientation_rpy": [3.14, 0.0, 0.0],
            }
        )


def test_maniskill_native_tool_tip_orientation_desc() -> None:
    coords = Coordinates(np.zeros(3), np.eye(3), tcp="native_tool_tip")
    desc = coords.description()
    assert "no gripper jaws" in desc["orientation"]
    assert "closes the jaws" not in desc["orientation"]


def test_robopaint_prompt_dynamic_waypoint_limit() -> None:
    p_default, _ = render_prompts("robopaint")
    assert "Pack 8 to 32 waypoints" in p_default
    p16, _ = render_prompts("robopaint", max_actions_per_call=16)
    assert "Pack 8 to 16 waypoints" in p16
    p4, _ = render_prompts("robopaint", max_actions_per_call=4)
    assert "Pack up to 4 waypoints" in p4
    assert "Pack 8 to" not in p4


def test_rltoolkit_list_tools_without_init_output_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rpent.utils.logging as rpent_logging

    monkeypatch.setattr(rpent_logging, "_output_dir", None)
    env = FakeRoboUniverse()
    tk = RLToolkit(
        runtime_kwargs={"env": env, "sam3_client": None, "max_episode_steps": 10},
        environment="robouniverse",
        record_artifacts=False,
    )
    tools = tk.list_tools()
    assert {t.name for t in tools} >= {"view_env", "execute_actions"}


# ---------------------------------------------------------------------------
# Phase 1b & 1c: [P0-5, P1-3, P1-8, P2-1] Sim2Real, SO-100, Divergence Zeroing
# ---------------------------------------------------------------------------


def test_robopaint_disables_sim2real_under_stage3_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RPENT_SIM2REAL_CONFIG", "stage3")
    prims = object.__new__(RoboPaintRLPrimitives)
    prims._init_perception(
        env=SimpleNamespace(),
        sam3_client=None,
        check_cancelled=lambda: None,
        record_artifacts=False,
        max_episode_steps=10,
        sim2real=Sim2RealPerturbationConfig(enabled=False),
    )
    prims.configure_sim2real("stage3", episode_seed=42)
    assert prims.sim2real is None
    assert prims._sim2real_cfg.enabled is False
    assert prims._perturber is None
    gray = np.full((32, 32, 3), 180, dtype=np.uint8)
    cap = prims._build_capture("overhead", gray, None, {}, {}, step_idx=0)
    np.testing.assert_array_equal(cap.raw_rgb, gray)
    np.testing.assert_array_equal(cap.annotated_rgb, gray)


def test_sim2real_extrinsic_jitter_is_world_origin_invariant() -> None:
    from dataclasses import replace

    cfg = replace(
        Sim2RealPerturbationConfig.stage3_default(),
        perturb_prob=1.0,
        ext_trans_jitter_m=0.006,
        ext_rot_jitter_deg=1.0,
    )
    p1 = Sim2RealPerturber(cfg, episode_seed=123)
    p2 = Sim2RealPerturber(cfg, episode_seed=123)

    rot_c2w = Rotation.from_euler("xyz", [2.6, 0.2, -0.4]).as_matrix()
    c2w_1 = np.eye(4, dtype=np.float64)
    c2w_1[:3, :3] = rot_c2w
    c2w_1[:3, 3] = [0.4, -0.2, 1.3]

    shift = np.array([10.0, -25.0, 5.0], dtype=np.float64)
    c2w_2 = c2w_1.copy()
    c2w_2[:3, 3] += shift

    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    depth = np.ones((16, 16), dtype=np.float32)
    _, _, cal_1 = p1.perturb_capture(
        "external", rgb, depth, {"camera_to_world": c2w_1.tolist()}, step_idx=0
    )
    _, _, cal_2 = p2.perturb_capture(
        "external", rgb, depth, {"camera_to_world": c2w_2.tolist()}, step_idx=0
    )
    j_c2w_1 = np.asarray(cal_1["camera_to_world"], dtype=np.float64)
    j_c2w_2 = np.asarray(cal_2["camera_to_world"], dtype=np.float64)

    p_cam = np.array([0.05, -0.03, -0.85, 1.0], dtype=np.float64)
    delta_1 = (j_c2w_1 @ p_cam)[:3] - (c2w_1 @ p_cam)[:3]
    delta_2 = (j_c2w_2 @ p_cam)[:3] - (c2w_2 @ p_cam)[:3]
    np.testing.assert_allclose(delta_1, delta_2, atol=1e-12)
    cam_disp = np.linalg.norm(j_c2w_2[:3, 3] - c2w_2[:3, 3])
    assert cam_disp < 0.04

    # Also verify 3D point-cloud fallback path (_perturb_world) right-multiplies c2w @ jitter
    # + world bias and stays world-origin translation invariant.
    cfg_no_drop = replace(cfg, edge_dropout_prob=0.0, specular_hole_ratio=0.0)
    pw1 = Sim2RealPerturber(cfg_no_drop, episode_seed=777)
    pw2 = Sim2RealPerturber(cfg_no_drop, episode_seed=777)
    # Build camera-frame points with z > 0 (+Z optical axis convention used by _perturb_world)
    u_grid, v_grid = np.meshgrid(
        np.linspace(-0.15, 0.15, 8, dtype=np.float64),
        np.linspace(-0.10, 0.10, 8, dtype=np.float64),
    )
    cam_cloud = np.stack([u_grid, v_grid, np.full_like(u_grid, 0.75)], axis=-1)
    world_1 = (np.einsum("ij,...j->...i", c2w_1[:3, :3], cam_cloud) + c2w_1[:3, 3]).astype(
        np.float32
    )
    world_2 = (world_1.astype(np.float64) + shift).astype(np.float32)

    _, pert_w1, _ = pw1.perturb_capture(
        "external", rgb[:8, :8], world_1, {"camera_to_world": c2w_1.tolist()}, step_idx=0
    )
    _, pert_w2, _ = pw2.perturb_capture(
        "external", rgb[:8, :8], world_2, {"camera_to_world": c2w_2.tolist()}, step_idx=0
    )
    disp_w1 = pert_w1.astype(np.float64) - world_1.astype(np.float64)
    disp_w2 = pert_w2.astype(np.float64) - world_2.astype(np.float64)
    np.testing.assert_allclose(disp_w1, disp_w2, atol=5e-5)
    assert float(np.max(np.linalg.norm(disp_w2, axis=-1))) < 0.08


def test_maniskill_so100_general_frame_faces_plus_x_and_1cm_pos_tol() -> None:
    import robots.rl.envs.maniskill as ms_mod

    src = Path(ms_mod.__file__).read_text(encoding="utf-8")
    assert '"sapien_cpu"' in src
    assert "max(config.position_tolerance_m, 0.010)" in src

    # SO-100 mounted with yaw = +pi/2 so its URDF -Y_base points toward +X_world table
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_euler("z", np.pi / 2).as_matrix()
    mat[:3, 3] = [-0.30, 0.0, 0.0]
    pose_obj = SimpleNamespace(to_transformation_matrix=lambda: mat[None, :, :])

    prims = object.__new__(ManiSkillRLPrimitives)
    prims.dual_arm = False
    prims.surface = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    prims.surface_kind = "table"
    prims.tool_capabilities = {"gripper": True}
    prims.arms = {
        "arm": SimpleNamespace(
            mount=SimpleNamespace(pose=pose_obj),
            agent=SimpleNamespace(uid="so100"),
        )
    }
    prims._refresh_coordinates()
    cube_general = prims.coordinates.points(np.array([0.05, 0.0, 0.02]))
    assert cube_general[0] > 0.30
    assert abs(cube_general[1]) < 1e-6


def test_robolab_episode_server_and_primitives_zero_progress_on_physics_diverged_and_abnormal_termination() -> None:
    # 1. RoboLabEpisodeEnvFacade._diverged forces score = 0.0
    facade = object.__new__(RoboLabEpisodeEnvFacade)
    facade._diverged = True
    facade.step_count = 37
    facade._last_finite_motion = {"status": {"score": 0.5}}
    status = facade.get_status()
    assert status["score"] == 0.0
    assert status["env_end_reason"] == "physics_diverged"
    assert status["truncated"] is True

    # 2. RoboLabRLPrimitives zeros progress on physics_diverged & abnormal termination, preserves on normal step_limit
    rl = object.__new__(RoboLabRLPrimitives)
    rl.infrastructure_error = None
    rl._success = False
    rl._progress_score = 0.5
    rl._status = {
        "terminated": False,
        "truncated": True,
        "env_end_reason": "physics_diverged",
    }
    assert rl.progress() == 0.0

    rl._status = {"terminated": True, "truncated": False}
    assert rl.progress() == 0.0

    rl._status = {"terminated": False, "truncated": True}
    assert rl.progress() == 0.5

    # 3. RoboDojoRLPrimitives zeros progress on abnormal drop, preserves on normal truncation
    rd = object.__new__(RoboDojoRLPrimitives)
    rd.infrastructure_error = None
    rd._success = False
    rd._progress_score = 0.5
    rd.env_steps = 40
    rd.env = SimpleNamespace(episode_ended=True)
    rd._cached_status = {"terminated": True, "truncated": False, "step_limit": 200}
    assert rd.progress() == 0.0
    assert rd.terminal_flags({}) == {"terminated": True, "truncated": False}

    rd.env_steps = 200
    rd._cached_status = {"terminated": False, "truncated": True, "step_limit": 200}
    assert rd.progress() == 0.5


# ---------------------------------------------------------------------------
# Phase 1d: [P1-2+, Feat-1] Protocol Classification, Monotonic Retry & 3-Tier Parallelism
# ---------------------------------------------------------------------------


def test_malformed_xml_and_missing_think_classified_as_tool_syntax_malformed() -> None:
    kind1, sub1, _ = classify_empty_tool_calls("<think>planning without closing tag")
    assert kind1 == "tool_syntax_malformed" and sub1 == "missing_think_end"

    kind2, sub2, _ = classify_empty_tool_calls(
        "<think>ok</think><tool_call><function=segment><parameter=prompt>cube"
    )
    assert kind2 == "tool_syntax_malformed" and sub2 == "unclosed_tool_call"


def test_plain_text_reply_classified_as_plain_text_early_exit() -> None:
    kind, sub, _ = classify_empty_tool_calls(
        "<think>Looks finished to me.</think>The task is done."
    )
    assert kind == "plain_text_early_exit" and sub == "plain_text_early_exit"


def test_episode_cumulative_retry_limit_never_resets_after_valid_turn() -> None:
    opened = {
        "environment": "libero",
        "system_prompt": "sys",
        "user_message": "usr",
        "initial_observation": json.dumps({"step": 0}),
        "image_cameras": ["agentview", "wrist"],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "view_env",
                    "parameters": {
                        "type": "object",
                        "properties": {"camera": {"type": "string"}},
                    },
                },
            }
        ],
    }
    conv = _conv_from_opened(
        opened, max_parallel_read_calls=8, max_output_retries=1
    )
    # First protocol violation spends the single episode retry budget
    _, _, _, should_retry_1 = conv.record_protocol_error_or_retry(
        "tool_syntax_malformed", "Malformed tool call"
    )
    assert should_retry_1 is True
    assert conv.output_retries == 1

    # Valid turn executes cleanly — MUST NOT reset output_retries!
    valid_calls = [{"id": "c1", "name": "view_env", "arguments": '{"camera": "all"}'}]
    err_kind, _, parsed, _ = conv.validate_or_retry_batch(valid_calls)
    assert err_kind is None and parsed is not None
    conv.append_assistant(content=None, tool_calls=valid_calls)
    conv.append_tool_result(
        tool_name="view_env",
        tool_call_id="c1",
        text='{"step": 0, "images": [{"camera": "agentview"}, {"camera": "wrist"}]}',
    )
    assert conv.output_retries == 1

    # Second protocol violation later in the same episode immediately terminates (should_retry=False)!
    _, _, _, should_retry_2 = conv.record_protocol_error_or_retry(
        "plain_text_early_exit", "Do not reply with plain text"
    )
    assert should_retry_2 is False
    assert conv.output_retries == 2


def test_tier1_and_tier3_strictly_exclusive() -> None:
    tools = {
        name: {"type": "object", "properties": {}, "additionalProperties": True}
        for name in ("view_env", "segment", "back_project", "execute_actions")
    }
    for bad_batch in (
        [
            {"id": "1", "name": "view_env", "arguments": "{}"},
            {"id": "2", "name": "view_env", "arguments": "{}"},
        ],
        [
            {"id": "1", "name": "view_env", "arguments": "{}"},
            {"id": "2", "name": "segment", "arguments": '{"prompt": "cup"}'},
        ],
        [
            {"id": "1", "name": "segment", "arguments": '{"prompt": "cup"}'},
            {"id": "2", "name": "execute_actions", "arguments": '{"actions": []}'},
        ],
        [
            {"id": "1", "name": "execute_actions", "arguments": '{"actions": []}'},
            {"id": "2", "name": "execute_actions", "arguments": '{"actions": []}'},
        ],
    ):
        err_kind, err_msg, parsed = validate_tool_calls_batch(
            bad_batch, tools, "libero", max_parallel_read_calls=8
        )
        assert err_kind == "tool_parallel_violation" and err_msg and parsed is None


def test_tier2_allows_up_to_M_mixed_readonly_calls_and_rejects_M_plus_1() -> None:
    tools = {
        "segment": {
            "type": "object",
            "properties": {"prompt": {"type": "string"}, "camera": {"type": "string"}},
            "required": ["prompt"],
            "additionalProperties": False,
        },
        "back_project": {
            "type": "object",
            "properties": {
                "mask_id": {"type": "string"},
                "pixel": {"type": "array"},
                "camera": {"type": "string"},
                "step": {"type": "integer"},
            },
            "additionalProperties": False,
        },
    }
    seen = {(0, "agentview"), (0, "wrist")}
    known = {"m_prev": (0, "agentview")}
    calls_4 = [
        {"id": "1", "name": "segment", "arguments": '{"prompt": "bowl", "camera": "agentview"}'},
        {"id": "2", "name": "segment", "arguments": '{"prompt": "plate", "camera": "wrist"}'},
        {"id": "3", "name": "back_project", "arguments": '{"mask_id": "m_prev"}'},
        {
            "id": "4",
            "name": "back_project",
            "arguments": '{"pixel": [100, 200], "camera": "agentview", "step": 0}',
        },
    ]
    err_kind, err_msg, parsed = validate_tool_calls_batch(
        calls_4,
        tools,
        "libero",
        max_parallel_read_calls=4,
        seen_views=seen,
        known_mask_ids=known,
        latest_step=0,
        default_camera="agentview",
        enforce_seen_views=True,
    )
    assert err_kind is None and err_msg is None and parsed is not None and len(parsed) == 4

    err_kind_5, _, parsed_5 = validate_tool_calls_batch(
        [
            *calls_4,
            {"id": "5", "name": "segment", "arguments": '{"prompt": "mug", "camera": "agentview"}'},
        ],
        tools,
        "libero",
        max_parallel_read_calls=4,
        seen_views=seen,
        known_mask_ids=known,
        latest_step=0,
        default_camera="agentview",
        enforce_seen_views=True,
    )
    assert err_kind_5 == "tool_parallel_violation" and parsed_5 is None


def test_seen_views_blocks_unobserved_step_and_implicit_latest_step_after_unobserved_action() -> None:
    opened = {
        "environment": "libero",
        "system_prompt": "sys",
        "user_message": "usr",
        "initial_observation": json.dumps({"step": 0}),
        "image_cameras": ["agentview", "wrist"],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "segment",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "prompt": {"type": "string"},
                            "camera": {"type": ["string", "null"]},
                            "step": {"type": ["integer", "null"]},
                        },
                        "required": ["prompt"],
                    },
                },
            }
        ],
    }
    conv = _conv_from_opened(opened, max_parallel_read_calls=8)
    # Simulate execute_actions(observe="none") advancing snapshot step to 1 with 0 returned images
    conv.append_tool_result(
        tool_name="execute_actions",
        tool_call_id="act_1",
        text=json.dumps({"final_state": {"step": 1}}),
    )
    assert conv.latest_step == 1
    assert (1, "agentview") not in conv.seen_views

    # Implicit step=None (resolves to latest_step=1) MUST be blocked because step 1 wasn't observed!
    err_imp, _, parsed_imp, _ = conv.validate_or_retry_batch(
        [{"id": "1", "name": "segment", "arguments": '{"prompt": "cube", "camera": "agentview"}'}]
    )
    assert err_imp == "tool_unseen_view" and parsed_imp is None

    # Explicit step=0 (which WAS observed on opening) MUST be allowed!
    err_s0, _, parsed_s0, _ = conv.validate_or_retry_batch(
        [
            {
                "id": "2",
                "name": "segment",
                "arguments": '{"prompt": "cube", "camera": "agentview", "step": 0}',
            }
        ]
    )
    assert err_s0 is None and parsed_s0 is not None


def test_known_mask_ids_blocks_same_turn_blind_guess_and_allows_prior_turn_mask() -> None:
    tools = {
        "segment": {
            "type": "object",
            "properties": {"prompt": {"type": "string"}},
            "required": ["prompt"],
        },
        "back_project": {
            "type": "object",
            "properties": {"mask_id": {"type": "string"}},
        },
    }
    seen = {(0, "external")}
    err_guess, _, parsed_guess = validate_tool_calls_batch(
        [
            {"id": "1", "name": "segment", "arguments": '{"prompt": "cube"}'},
            {"id": "2", "name": "back_project", "arguments": '{"mask_id": "m_0_external_1"}'},
        ],
        tools,
        "robouniverse",
        max_parallel_read_calls=8,
        seen_views=seen,
        known_mask_ids={},
        latest_step=0,
        default_camera="external",
        enforce_seen_views=True,
    )
    assert err_guess == "tool_unknown_mask_id" and parsed_guess is None

    err_prior, _, parsed_prior = validate_tool_calls_batch(
        [{"id": "1", "name": "back_project", "arguments": '{"mask_id": "m_0_external_1"}'}],
        tools,
        "robouniverse",
        max_parallel_read_calls=8,
        seen_views=seen,
        known_mask_ids={"m_0_external_1": (0, "external")},
        latest_step=0,
        default_camera="external",
        enforce_seen_views=True,
    )
    assert err_prior is None and parsed_prior is not None


def test_simpool_execute_batch_runs_sam3_truly_concurrently_with_deterministic_mask_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Cal:
        arms = ("arm",)
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.array([0.3, 0.0, 0.1]), np.array([np.pi, 0.0, 0.0])

        def opening(self, q, arm):
            return 1.0

    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _m, _q: Cal()),
    )

    barrier = threading.Barrier(2, timeout=3.0)
    batch_queries_calls: list[list[str]] = []

    class ConcurrentSam3:
        def segment_queries(
            self, image_bytes: bytes, prompts: list[str], *, min_score: float = 0.0
        ):
            del image_bytes, min_score
            batch_queries_calls.append(list(prompts))
            # Wait for the concurrent wrist segment thread to prove lock-free parallelism!
            barrier.wait()
            out = []
            for idx, _p in enumerate(prompts):
                m = np.zeros((24, 32), dtype=bool)
                m[4 + idx : 12 + idx, 6:16] = True
                out.append(
                    [SimpleNamespace(found=True, mask=m, box=None, score=0.9, reason=None)]
                )
            return out

        def segment(
            self,
            image_bytes: bytes,
            *,
            text_prompt: str | None = None,
            point: Any = None,
            min_score: float = 0.0,
        ):
            del image_bytes, text_prompt, point, min_score
            barrier.wait()
            m = np.zeros((24, 32), dtype=bool)
            m[8:16, 10:20] = True
            return SimpleNamespace(found=True, mask=m, box=None, score=0.88, reason=None)

    env = _build_rgbd_env()
    host, _ = _host(env, budget=50, sam3=ConcurrentSam3())
    try:
        receipts = host.execute_batch(
            {
                "calls": [
                    {"name": "segment", "arguments": {"prompt": "red_block", "camera": "external"}},
                    {"name": "segment", "arguments": {"prompt": "gripper_tip", "camera": "wrist"}},
                    {"name": "segment", "arguments": {"prompt": "blue_tray", "camera": "external"}},
                ]
            }
        )
        assert len(receipts) == 3
        parsed = [json.loads(r["text"]) for r in receipts]
        # Same-frame (external, step=0) prompts were coalesced into one segment_queries RPC,
        # while wrist ran concurrently across the threading.Barrier, and mask_ids follow strict 0..k-1 order!
        assert batch_queries_calls == [["red_block", "blue_tray"]]
        assert [p["mask_id"] for p in parsed] == [
            "m_0_external_1",
            "m_0_wrist_2",
            "m_0_external_3",
        ]
    finally:
        host.close()


# ---------------------------------------------------------------------------
# Phase 2a & 2b: RoboUniverse Full Physics/IK/RGB-D/Settle & 6 RL Optimizations
# ---------------------------------------------------------------------------


def test_robouniverse_commanded_q_preserves_gripper_clamping_force_and_inactive_arm_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _, meta = _ru_fixture(tmp_path, "agilex")
    cal = RoboUniverseKinematics.from_config(path, meta)
    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _m, _q: cal),
    )

    class ClampingBimanualEnv(FakeRoboUniverse):
        def __init__(self) -> None:
            super().__init__(robot="agilex")
            self.q = np.zeros(16, dtype=np.float64)
            self.q[6:8] = [0.05, -0.05]
            self.commands: list[np.ndarray] = []

        def get_env_meta(self):
            return dict(meta, seed=0, control_dt_s=1.0 / 30.0)

        def step_joints(self, target):
            cmd = np.asarray(target, dtype=np.float64).copy()
            self.commands.append(cmd)
            self.q = cmd.copy()
            self.q[6] = max(cmd[6], 0.02)
            self.q[7] = min(cmd[7], -0.02)
            self.q[9] = cmd[9] - 0.03
            self.observation_step += 1
            return self.get_obs()

    env = ClampingBimanualEnv()
    host, _ = _host(env, budget=200)
    try:
        _call(
            host,
            "execute_actions",
            actions=[{"action": "set_gripper", "arm": "left", "opening": 0.0}],
        )
        assert env.q[6] == pytest.approx(0.02)
        assert env.q[9] == pytest.approx(-0.03)

        env.commands.clear()
        cur_xyz, _ = cal.pose(env.q, "left")
        lift_xyz_cm = ((cur_xyz + np.array([0.0, 0.0, 0.06])) * 100.0).tolist()
        res = json.loads(
            _call(
                host,
                "execute_actions",
                actions=[{"action": "move_to", "arm": "left", "xyz": lift_xyz_cm}],
            )["text"]
        )
        assert res["results"][0]["status"] == "reached"
        assert len(env.commands) >= 1
        for cmd in env.commands:
            assert cmd[6] == pytest.approx(0.0)
            assert cmd[7] == pytest.approx(0.0)
            assert cmd[9] == pytest.approx(0.0)
        assert env.q[9] == pytest.approx(-0.03)
    finally:
        host.close()


def test_agilex_piper_and_piper_x_tcp_calibrated_to_0_122m_and_shared_forward_fallback(
    tmp_path: Path,
) -> None:
    mounts_json = json.loads(
        (
            Path(__file__).resolve().parents[4]
            / "robots/rl/robouniverse/models/default_mounts.json"
        ).read_text(encoding="utf-8")
    )
    for case_id, entry in mounts_json.items():
        if case_id.startswith("agx"):
            for side in ("left", "right"):
                assert entry["arms"][side]["tcp_xyz_m"] == [0.0, 0.0, 0.122]

    path, _, meta = _ru_fixture(tmp_path, "agilex")
    urdf = path.with_name("model.urdf")
    urdf.write_text(urdf.read_text().replace('"link0"', '"arm_base"'))
    meta["joint_names"] = [
        f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 9)
    ]
    meta["piper_urdf"] = str(urdf)
    mounts = {
        "left": {"mount_xyz_m": [-0.3, 0.0, 0.0], "mount_quat_wxyz": [1, 0, 0, 0]},
        "right": {"mount_xyz_m": [0.3, 0.0, 0.0], "mount_quat_wxyz": [1, 0, 0, 0]},
    }
    cfg = _default_config(meta, mounts)
    assert cfg["arms"]["left"]["tcp_xyz_m"] == [0.0, 0.0, 0.122]
    assert cfg["arms"]["right"]["tcp_xyz_m"] == [0.0, 0.0, 0.122]

    fwd = _infer_shared_forward(mounts, meta={})
    assert fwd is not None
    assert np.linalg.norm(fwd) == pytest.approx(1.0)
    assert abs(fwd[1]) == pytest.approx(1.0)

    prompt_text, _ = render_prompts("robouniverse", max_parallel_read_calls=8)
    assert "state.left.pose.xyz" in prompt_text and "42%" in prompt_text
    assert "and reobserve" not in prompt_text
    assert "last commanded targets" in prompt_text


def test_robouniverse_cartesian_recovery_for_nonzero_finger_limits_and_slash_joints(
    tmp_path: Path,
) -> None:
    path, _, meta = _ru_fixture(tmp_path, "agilex")
    urdf = path.with_name("model.urdf")
    urdf.write_text(urdf.read_text().replace('"link0"', '"arm_base"'))
    meta["joint_names"] = [
        f"{side}/joint{i}" for side in ("left", "right") for i in range(1, 9)
    ]
    meta["action_lower"] = [-2.5] * 6 + [0.0001, -0.035] + [-2.5] * 6 + [-0.002, -0.035]
    meta["action_upper"] = [2.5] * 6 + [0.04, -0.0002] + [2.5] * 6 + [0.035, -0.0001]
    meta["piper_urdf"] = str(urdf)
    yaw_quat = [2**-0.5, 0.0, 0.0, 2**-0.5]
    mounts = {
        "left": {"mount_xyz_m": [-0.3, 0.0, 0.0], "mount_quat_wxyz": yaw_quat},
        "right": {"mount_xyz_m": [0.3, 0.0, 0.0], "mount_quat_wxyz": yaw_quat},
    }
    cfg = _default_config(meta, mounts)
    cal = RoboUniverseKinematics.from_config(cfg, meta)
    assert cal.arms == ("left", "right")
    q_init = np.zeros(16)
    q_init[6:8] = [0.0001, -0.0002]
    q_init[14:16] = [-0.002, -0.0001]
    assert cal.opening(q_init, "left") == pytest.approx(0.0, abs=1e-6)
    q_open = cal.gripper(q_init, "left", 1.0)
    np.testing.assert_allclose(q_open[6:8], [0.04, -0.035])
    assert cal.opening(q_open, "left") == pytest.approx(1.0, abs=1e-6)


def test_robouniverse_dynamic_camera_switch_depth_binding_and_rl_strict_depth_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    active_target = ["/World/cameras/external_cam"]

    class FakeRel:
        def GetTargets(self):
            return list(active_target)

    class FakeProduct:
        def __init__(self, _prim):
            pass

        def GetCameraRel(self):
            return FakeRel()

    class FakeStage:
        def GetPrimAtPath(self, p):
            return SimpleNamespace(IsValid=lambda: bool(p))

    fake_usd_render = SimpleNamespace(Product=FakeProduct)
    stage = FakeStage()
    rp_key = "/Render/RenderProduct_Replicator"
    rp_slots: dict[tuple[str, str], int] = {}
    rgbd_dir = tmp_path / "_rpent_rgbd"

    rgb_ext = np.full((32, 48, 3), 40, dtype=np.uint8)
    rgb_wri = np.full((32, 48, 3), 190, dtype=np.uint8)
    depth_ext = np.full((32, 48), 1.25, dtype=np.float32)
    depth_wri = np.full((32, 48), 0.35, dtype=np.float32)
    usd_cam = {"focal": 24.0, "ha": 20.955, "va": 15.2908, "hao": 0.0, "vao": 0.0}

    cam_1 = _resolve_live_camera_path(
        stage, rp_key, "/World/cameras/external_cam", fake_usd_render
    )
    s1 = _write_rgbd_capture_slot(
        rgbd_dir=rgbd_dir,
        rp_slot_ids=rp_slots,
        rp_key=rp_key,
        cam_path=cam_1,
        rgb_u8=rgb_ext,
        depth_m=depth_ext,
        c2w=np.eye(4),
        usd_camera=usd_cam,
        seq=1,
    )
    active_target[0] = "/World/agilex/left_arm/link6/wrist_cam"
    cam_2 = _resolve_live_camera_path(
        stage, rp_key, "/World/cameras/external_cam", fake_usd_render
    )
    s2 = _write_rgbd_capture_slot(
        rgbd_dir=rgbd_dir,
        rp_slot_ids=rp_slots,
        rp_key=rp_key,
        cam_path=cam_2,
        rgb_u8=rgb_wri,
        depth_m=depth_wri,
        c2w=np.eye(4),
        usd_camera=usd_cam,
        seq=2,
    )
    assert s1 == 0 and s2 == 1
    collected = _collect_rgbd_for_observation(
        {"rgb": {"external": rgb_ext, "wrist": rgb_wri}}, {}, tmp_path
    )
    assert set(collected) == {"external", "wrist"}
    assert collected["external"]["depth_m"].shape == (32, 48)
    assert float(collected["external"]["depth_m"][0, 0]) == pytest.approx(1.25)
    assert float(collected["wrist"]["depth_m"][0, 0]) == pytest.approx(0.35)
    assert (
        collected["wrist"]["camera_prim_path"]
        == "/World/agilex/left_arm/link6/wrist_cam"
    )

    no_depth_env = FakeRoboUniverse()
    with pytest.raises(WorkerInfrastructureError) as exc_info:
        _host(no_depth_env, require_rgbd_cartesian=True)
    assert exc_info.value.retryable is True
    assert exc_info.value.detail["kind"] == "robouniverse_missing_rgbd_or_kinematics"

    class Cal:
        arms = ("arm",)
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.zeros(3), np.zeros(3)

        def opening(self, q, arm):
            return 1.0

    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _m, _q: Cal()),
    )
    mask = np.zeros((24, 32), dtype=bool)
    mask[4:12, 6:18] = True
    seg = SimpleNamespace(found=True, mask=mask, box=None, score=0.9, reason=None)
    host, _ = _host(
        FakeRoboUniverse(),
        require_rgbd_cartesian=False,
        sam3=SimpleNamespace(segment=lambda *a, **k: seg),
    )
    try:
        seg_reply = json.loads(
            _call(host, "segment", camera="external", prompt="handle")["text"]
        )
        assert "box" in seg_reply and seg_reply["mask_id"] == "m_0_external_1"
        assert seg_reply["geometry_unavailable"] == "missing_depth"
        bp_reply = json.loads(
            _call(host, "back_project", mask_id=seg_reply["mask_id"])["text"]
        )
        assert "error" in bp_reply
    finally:
        host.close()


def test_robouniverse_bounded_nullspace_ik_and_0_6s_settle_triggers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Real 7-DoF Franka URDF IK near joint limit stays within ||q - current||_inf <= 0.65 rad
    franka_meta = {
        "case": "franka_nullspace_test",
        "robot": "franka",
        "joint_names": [f"panda_joint{i}" for i in range(1, 8)]
        + ["panda_finger_joint1", "panda_finger_joint2"],
        "joint_units": ["rad"] * 7 + ["m", "m"],
        "action_lower": [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0.0, 0.0],
        "action_upper": [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.04, 0.04],
    }
    franka_mounts = {"arm": {"mount_xyz_m": [0.0, 0.0, 0.0], "mount_quat_wxyz": [1, 0, 0, 0]}}
    cal = RoboUniverseKinematics.from_config(
        _default_config(franka_meta, franka_mounts), franka_meta
    )
    current = np.array([0.0, -0.5, 0.0, -2.1, 0.0, 1.6, 0.785, 0.02, 0.02])
    known = current + np.array([0.12, 0.08, -0.15, -0.10, 0.14, 0.09, -0.20, 0.0, 0.0])
    goal_xyz, goal_rpy = cal.pose(known)
    solved = cal.move(current, None, goal_xyz, goal_rpy)
    assert np.max(np.abs(solved[:7] - current[:7])) <= 0.65 + 1e-9
    solved_xyz, _ = cal.pose(solved)
    np.testing.assert_allclose(solved_xyz, goal_xyz, atol=0.005)

    # 2. table_height & wrist_camera_arm metadata
    path_agx, _, meta_agx = _ru_fixture(tmp_path, "agilex")
    meta_agx["table_top_z_m"] = 0.35
    meta_agx["wrist_camera_arm"] = "left"
    cal_agx = RoboUniverseKinematics.from_config(path_agx, meta_agx)
    assert cal_agx.frame.table_height_m == pytest.approx(0.35 - 0.40)

    # 3. 0.6s settle dual-trigger matrix
    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _m, _q: cal),
    )

    class FrankaSettleEnv(FakeRoboUniverse):
        def __init__(self) -> None:
            super().__init__(robot="franka")
            self.q = current.copy()
            self.probes: list[int] = []

        def get_env_meta(self):
            return dict(franka_meta, seed=0, control_dt_s=1.0 / 30.0)

        def get_camera_rgbd(self):
            depth = np.full((24, 32), 1.0, dtype=np.float32)
            K = [[32.0, 0.0, 16.0], [0.0, 32.0, 12.0], [0.0, 0.0, 1.0]]
            return {
                cam: {
                    "depth_m": depth,
                    "intrinsic_K": K,
                    "camera_to_world": np.eye(4).tolist(),
                }
                for cam in ("external", "wrist")
            }

        def probe_success(self):
            self.probes.append(self.observation_step)
            return False

    env = FrankaSettleEnv()
    host, opened = _host(
        env, budget=100, sam3=SimpleNamespace(segment=lambda *a, **k: None)
    )
    try:
        tool_names = [t["function"]["name"] for t in opened["tools"]]
        assert tool_names == ["view_env", "segment", "back_project", "execute_actions"]
        assert "finish" not in tool_names
        init_coords = json.loads(opened["initial_observation"])["coordinates"]
        assert init_coords["wrist_camera_arm"] == "single"

        cur_xyz, _ = cal.pose(env.q, None)
        _call(
            host,
            "execute_actions",
            actions=[{"action": "set_gripper", "opening": 0.0}],
        )
        steps_after_close = env.observation_step
        assert steps_after_close < 10

        # Release gripper (opening 0.0 -> 1.0): batch_had_release=True -> triggers 0.6s settle (18 ticks)!
        _call(
            host,
            "execute_actions",
            actions=[{"action": "set_gripper", "opening": 1.0}],
        )
        steps_after_release = env.observation_step
        assert steps_after_release >= steps_after_close + 18

        # Immediate next batch (retreat move): is_retreat_after_release=True -> triggers 0.6s settle!
        retreat_cm = ((cur_xyz + np.array([0.0, 0.0, 0.03])) * 100.0).tolist()
        _call(
            host,
            "execute_actions",
            actions=[{"action": "move_to", "xyz": retreat_cm}],
        )
        steps_after_retreat = env.observation_step
        assert steps_after_retreat >= steps_after_release + 18

        # Subsequent ordinary move with remaining <= 200: NO settle in after_action_batch,
        # THEN finish(finalize=True) triggers 0.6s terminal settle before grading!
        move2_cm = ((cur_xyz + np.array([0.0, 0.0, 0.05])) * 100.0).tolist()
        _call(
            host,
            "execute_actions",
            actions=[{"action": "move_to", "xyz": move2_cm}],
        )
        steps_before_finish = env.observation_step
        fin = host.execute({"name": "finish", "arguments": {}, "finalize": True})
        assert fin["done"]
        assert env.observation_step > steps_before_finish
        assert env.observation_step <= 99
    finally:
        host.close()


def test_robouniverse_mps_uuid_env_remap_fast_640_clamp_and_max_workers_per_case_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-12345678-abcd-ef00-112233445566")
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/rpent_mps_gpu5")
    monkeypatch.setenv("CUDA_MPS_LOG_DIRECTORY", "/tmp/rpent_mps_gpu5")
    device, kit_env = _environment_for_kit(5)
    assert device == 5
    assert kit_env["CUDA_VISIBLE_DEVICES"] == "GPU-12345678-abcd-ef00-112233445566"
    assert kit_env["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/rpent_mps_gpu5"
    assert kit_env["RPENT_PHYSICAL_GPU"] == "5"
    assert _remap_isolated_cuda_arg("cuda:5") == "cuda:0"
    assert _remap_isolated_cuda_arg(5) == 0

    assert _clamp_fast_render_resolution((1280, 720), "fast") == (640, 360)
    assert _clamp_fast_render_resolution((1024, 768), "fast") == (640, 480)
    assert _clamp_fast_render_resolution((1280, 720), "high") == (1280, 720)
    K_scaled = _resolve_intrinsic_K(
        {"intrinsic_K": [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]},
        None,
        height=360,
        width=640,
        native_shape=[720, 1280],
    )
    np.testing.assert_allclose(
        K_scaled, [[450.0, 0.0, 320.0], [0.0, 450.0, 180.0], [0.0, 0.0, 1.0]]
    )

    async def scenario() -> None:
        pool = SimPoolManager(
            environment="robouniverse",
            gpus=[],
            num_workers=8,
            sim_python=sys.executable,
            sam3_endpoint=None,
            max_workers_per_case=2,
            max_episodes_per_worker=100,
        )
        cold_loads: dict[str, int] = {"000123": 0, "000456": 0}
        warm_reuses: dict[str, int] = {"000123": 0, "000456": 0}
        active_per_case: dict[str, int] = {"000123": 0, "000456": 0}
        peak_active_per_case: dict[str, int] = {"000123": 0, "000456": 0}

        def make_worker(wid: int) -> _WorkerHandle:
            w = _WorkerHandle(wid, None, SimpleNamespace(poll=lambda: None), None, None)
            state = {"loaded_case": None}

            async def fake_rpc(payload: dict[str, Any]) -> dict[str, Any]:
                op = payload["op"]
                if op == "open":
                    c = payload["task"]["case"]
                    if payload.get("require_reuse") and state["loaded_case"] == c:
                        warm_reuses[c] += 1
                    else:
                        cold_loads[c] += 1
                        state["loaded_case"] = c
                    active_per_case[c] += 1
                    peak_active_per_case[c] = max(
                        peak_active_per_case[c], active_per_case[c]
                    )
                    return {
                        "environment": "robouniverse",
                        "system_prompt": "s",
                        "user_message": "u",
                        "tools": [],
                        "initial_observation": "{}",
                        "image_cameras": [],
                        "images": [],
                        "init_state_id": 0,
                        "done": False,
                        "success": False,
                        "truncated": False,
                    }
                if op == "close":
                    c = state["loaded_case"]
                    if c is not None:
                        active_per_case[c] -= 1
                    return {"closed": True, "retained_case": c}
                if op == "evict_idle":
                    state["loaded_case"] = None
                    return {"evicted": True}
                raise AssertionError(op)

            w.rpc = fake_rpc
            return w

        for i in range(8):
            wh = make_worker(i)
            pool._workers.add(wh)
            pool._idle.put_nowait(wh)

        other_case_finished_while_wave1_running = False
        wave1_release = asyncio.Event()
        wave1_opened = 0
        wave1_two_ready = asyncio.Event()

        async def run_123(idx: int) -> None:
            nonlocal wave1_opened
            res = await pool.open_session(
                {"task": {"case": "000123", "reuse_runtime": True}}
            )
            sid = res["session_id"]
            wave1_opened += 1
            if wave1_opened == 2:
                wave1_two_ready.set()
            if idx < 2:
                await wave1_release.wait()
            else:
                await asyncio.sleep(0.01)
            await pool.close_session(sid)

        async def run_456() -> None:
            nonlocal other_case_finished_while_wave1_running
            await wave1_two_ready.wait()
            r1, r2 = await asyncio.gather(
                pool.open_session({"task": {"case": "000456", "reuse_runtime": True}}),
                pool.open_session({"task": {"case": "000456", "reuse_runtime": True}}),
            )
            await asyncio.gather(
                pool.close_session(r1["session_id"]),
                pool.close_session(r2["session_id"]),
            )
            other_case_finished_while_wave1_running = not wave1_release.is_set()
            wave1_release.set()

        try:
            tasks_123 = [asyncio.create_task(run_123(i)) for i in range(8)]
            task_456 = asyncio.create_task(run_456())
            await asyncio.gather(*tasks_123, task_456)
        finally:
            await pool.shutdown()

        assert other_case_finished_while_wave1_running is True
        assert peak_active_per_case["000123"] == 2
        assert cold_loads["000123"] == 2
        assert warm_reuses["000123"] == 6
        assert cold_loads["000456"] == 2

    asyncio.run(asyncio.wait_for(scenario(), timeout=10.0))


def test_liberopro_zero_torch_resolution_in_rpent_without_env_pollution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pickle
    import zipfile

    import robots.rl.envs.libero as libero_mod

    monkeypatch.delenv("LIBERO_TYPE", raising=False)
    libero_mod._load_variant_task_map.cache_clear()
    libero_mod._load_init_states_file.cache_clear()

    has_real_liberopro = False
    try:
        import importlib.util as _ilu

        has_real_liberopro = _ilu.find_spec("liberopro") is not None
    except Exception:
        has_real_liberopro = False

    if not has_real_liberopro:
        pkg_root = tmp_path / "fake_site"
        lp_dir = pkg_root / "liberopro" / "liberopro"
        (lp_dir / "benchmark").mkdir(parents=True)
        (pkg_root / "liberopro" / "__init__.py").write_text("")
        bddl_root = tmp_path / "bddl"
        init_root = tmp_path / "init"
        (bddl_root / "libero_spatial_lan").mkdir(parents=True)
        (init_root / "libero_spatial_lan").mkdir(parents=True)
        (bddl_root / "libero_spatial_lan" / "pick_bowl.bddl").write_text(
            "(define (problem test)\n  (:language grab the black bowl from table center)\n)\n"
        )
        init_file = init_root / "libero_spatial_lan" / "pick_bowl.pruned_init"
        with zipfile.ZipFile(init_file, "w") as zf:
            zf.writestr(
                "archive/data.pkl", pickle.dumps(np.ones((50, 12), dtype=np.float64))
            )
        (lp_dir / "__init__.py").write_text(
            f"def get_libero_path(k):\n"
            f"    return {str(bddl_root)!r} if k == 'bddl_files' else {str(init_root)!r}\n"
        )
        (lp_dir / "benchmark" / "__init__.py").write_text(
            "raise RuntimeError('benchmark __init__ must not be imported')\n"
        )
        (lp_dir / "benchmark" / "libero_suite_task_map.py").write_text(
            "libero_task_map = {'libero_spatial_lan': ['pick_bowl']}\n"
        )
        monkeypatch.syspath_prepend(str(pkg_root))

    bddl_path, init_states, language = libero_mod._resolve_task_descriptor(
        "libero_spatial_lan", 0, "pro"
    )
    assert Path(bddl_path).is_file()
    assert init_states.ndim == 2 and len(init_states) >= 50
    assert isinstance(language, str) and len(language) > 5
    assert "LIBERO_TYPE" not in __import__("os").environ
    assert "rlinf" not in sys.modules


def test_fast_render_native_shape_upsample_and_public_obs_exact_left_inverse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from robots.rl.robouniverse.runtime import _public_observation

    monkeypatch.setenv("RPENT_RENDER_QUALITY", "fast")
    rng = np.random.default_rng(7)
    for w_o, h_o in [(1280, 720), (960, 720), (1024, 768), (960, 540), (800, 600)]:
        w_f, h_f = _clamp_fast_render_resolution((w_o, h_o), "fast")
        arr_fast = rng.integers(0, 256, size=(h_f, w_f, 3), dtype=np.uint8)
        iy = (np.arange(h_o) * h_f) // h_o
        ix = (np.arange(w_o) * w_f) // w_o
        arr_up = arr_fast[iy][:, ix]
        assert arr_up.shape == (h_o, w_o, 3)
        obs = _public_observation(
            {
                "rgb": {"ext": arr_up, "wr": arr_up},
                "proprio": {"joint_position": np.zeros(7)},
            },
            {"external": "ext", "wrist": "wr"},
            7,
            0,
        )
        np.testing.assert_array_equal(obs["rgb"]["external"], arr_fast)
        np.testing.assert_array_equal(obs["rgb"]["wrist"], arr_fast)


def test_sitecustomize_ast_raw_pipe_and_sdg_stale_activated_node_pruning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ast
    import io
    import pickle
    import types

    from robots.rl.robouniverse.runtime import _SITECUSTOMIZE_CODE

    tree = ast.parse(_SITECUSTOMIZE_CODE)
    assert isinstance(tree, ast.Module)

    class _ShortChunkRawPipe(io.RawIOBase):
        def __init__(self) -> None:
            self._buf = bytearray()
            self._pos = 0

        def readable(self) -> bool:
            return True

        def writable(self) -> bool:
            return True

        def write(self, b) -> int:
            mv = memoryview(b).cast("B")
            take = min(len(mv), 7)
            self._buf.extend(mv[:take])
            return take

        def read(self, n: int = -1) -> bytes:
            if self._pos >= len(self._buf):
                return b""
            take = len(self._buf) - self._pos if n < 0 else min(n, 5, len(self._buf) - self._pos)
            out = bytes(self._buf[self._pos : self._pos + take])
            self._pos += take
            return out

        def readinto(self, b) -> int:
            mv = memoryview(b).cast("B")
            chunk = self.read(len(mv))
            mv[: len(chunk)] = chunk
            return len(chunk)

    raw_ns: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "_ExactRawPipeIO":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<sitecustomize>", "exec"), raw_ns)
        elif isinstance(node, ast.FunctionDef) and node.name == "_patch_replicator":
            for inner in node.body:
                if isinstance(inner, ast.FunctionDef) and inner.name == "_prune_stale_sdg_activated_nodes":
                    exec(
                        compile(ast.Module(body=[inner], type_ignores=[]), "<sitecustomize>", "exec"),
                        raw_ns,
                    )

    pipe_cls = raw_ns["_ExactRawPipeIO"]
    prune_fn = raw_ns["_prune_stale_sdg_activated_nodes"]

    raw_pipe = _ShortChunkRawPipe()
    wrapped = pipe_cls(raw_pipe)
    payload = {"obs": list(range(64)), "msg": "unbuffered_pipe_roundtrip"}
    pickle.dump(payload, wrapped)
    assert pickle.load(wrapped) == payload

    class _DeadPyNode:
        def get_attributes(self):
            raise TypeError("Invalid NodeObj object in Py_Node in getAttributes")

    fake_sdg = types.SimpleNamespace(
        _graphNodes={
            "/Render/PostProcess/SDGPipeline/Replicator_LdrColorSDhostPtr": object(),
            "/Render/PostProcess/SDGPipeline/Replicator_01_LdrColorSDhostPtr": object(),
            "/Render/PostProcess/SDGPipeline/Replicator_02_DeadNode": _DeadPyNode(),
        },
        _activatedNodePaths=[
            "/Render/PostProcess/SDGPipeline/Replicator_LdrColorSDhostPtr",
            "/Render/PostProcess/SDGPipeline/Replicator_01_LdrColorSDhostPtr",
            "/Render/PostProcess/SDGPipeline/Replicator_02_LdrColorSDhostPtr",
            "/Render/PostProcess/SDGPipeline/Replicator_02_DeadNode",
        ],
    )
    fake_omni = types.ModuleType("omni")
    fake_sd_mod = types.ModuleType("omni.syntheticdata")
    fake_sd_mod.SyntheticData = types.SimpleNamespace(Get=lambda: fake_sdg)
    fake_omni.syntheticdata = fake_sd_mod
    monkeypatch.setitem(sys.modules, "omni", fake_omni)
    monkeypatch.setitem(sys.modules, "omni.syntheticdata", fake_sd_mod)

    prune_fn()
    assert "/Render/PostProcess/SDGPipeline/Replicator_02_DeadNode" not in fake_sdg._graphNodes
    assert fake_sdg._activatedNodePaths == [
        "/Render/PostProcess/SDGPipeline/Replicator_LdrColorSDhostPtr",
        "/Render/PostProcess/SDGPipeline/Replicator_01_LdrColorSDhostPtr",
    ]

    # Verify _patch_pil_image_module safely handles 0x0 unmaterialized late render-product screenshots.
    pil_ns: dict[str, object] = {
        "os": __import__("os"),
        "Path": Path,
        "_TINY_PNG": b"\x89PNG\r\n\x1a\n",
        "_is_probe_path": lambda _fp: False,
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_patch_pil_image_module":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<sitecustomize>", "exec"), pil_ns)

    class _FakeImg:
        def __init__(self, size: tuple[int, int]) -> None:
            self.size = size

        def save(self, fp, format=None, **params):
            raise SystemError("tile cannot extend outside image")

    fake_pil_mod = types.SimpleNamespace(Image=_FakeImg)
    pil_ns["_patch_pil_image_module"](fake_pil_mod)
    out_png = Path(f"/tmp/test_empty_pil_{__import__('os').getpid()}.png")
    try:
        _FakeImg((0, 0)).save(out_png)
        assert out_png.read_bytes() == b"\x89PNG\r\n\x1a\n"
    finally:
        out_png.unlink(missing_ok=True)


def test_libero_numpy_storage_unpickler_loads_torch_tensor_archive_with_zero_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins
    import io
    import pickle
    import types
    import zipfile

    import robots.rl.envs.libero as libero_mod

    expected = np.arange(40, dtype=np.float32).reshape(5, 8) + 0.25

    class _FakeFloatStorage:
        pass

    _FakeFloatStorage.__module__ = "_fake_torch_mod"
    _FakeFloatStorage.__name__ = "FloatStorage"
    _FakeFloatStorage.__qualname__ = "FloatStorage"

    def _fake_rebuild_v2(*args):
        return args

    _fake_rebuild_v2.__module__ = "_fake_torch_utils_mod"
    _fake_rebuild_v2.__name__ = "_rebuild_tensor_v2"
    _fake_rebuild_v2.__qualname__ = "_rebuild_tensor_v2"

    fake_t = types.ModuleType("_fake_torch_mod")
    fake_t.FloatStorage = _FakeFloatStorage
    fake_tu = types.ModuleType("_fake_torch_utils_mod")
    fake_tu._rebuild_tensor_v2 = _fake_rebuild_v2
    monkeypatch.setitem(sys.modules, "_fake_torch_mod", fake_t)
    monkeypatch.setitem(sys.modules, "_fake_torch_utils_mod", fake_tu)

    class _TensorRef:
        def __reduce__(self):
            return (
                _fake_rebuild_v2,
                ("PERSIST_0", 0, (5, 8), (8, 1), False, {}),
            )

    class _TorchZipPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if obj == "PERSIST_0":
                return ("storage", _FakeFloatStorage, "0", "cpu", 40)
            return None

    pkl_buf = io.BytesIO()
    _TorchZipPickler(pkl_buf, protocol=2).dump(_TensorRef())
    raw_pkl = (
        pkl_buf.getvalue()
        .replace(b"_fake_torch_utils_mod", b"torch._utils")
        .replace(b"_fake_torch_mod", b"torch")
    )

    archive_path = tmp_path / "tensor_states.pruned_init"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("archive/data.pkl", raw_pkl)
        zf.writestr("archive/data/0", expected.tobytes())

    libero_mod._load_init_states_file.cache_clear()
    orig_import = builtins.__import__

    def _forbid_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch import is forbidden in lightweight libero worker")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_torch)
    loaded = libero_mod._load_init_states_file(str(archive_path))
    assert loaded.dtype == np.float64
    np.testing.assert_allclose(loaded, expected.astype(np.float64))




