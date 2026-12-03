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

"""Regression tests for RoboPaint/RoboUniverse alignment and RoboLab/RoboDojo fixes."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from robots.rl.envs.robodojo import RoboDojoRLPrimitives
from robots.rl.envs.robopaint import RoboPaintRLPrimitives
from robots.rl.pool.manager import SimPoolManager, _task_affinity_key
from robots.rl.pool.router import SimPoolRouter
from robots.rl.pool.vram import _is_retryable_open_http_error, is_oom_or_crash_error
from robots.rl.reward.pool import create_pool_app
from robots.rl.sim2real import Sim2RealPerturbationConfig, Sim2RealPerturber
from robots.robodojo.agent_support import _arm_target
from robots.robolab.episode_server import RoboLabEpisodeRuntime
from tools.rl import serve


def test_robopaint_sim2real_is_isolated_and_none_depth_is_safe() -> None:
    cfg = Sim2RealPerturbationConfig.stage3_default()
    perturber = Sim2RealPerturber(cfg, episode_seed=42)
    rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
    new_rgb, new_depth, new_cal = perturber.perturb_capture(
        "overhead", rgb, None, {"k": 1}, step_idx=0
    )
    assert new_rgb.shape == (32, 32, 3)
    assert new_depth is None
    assert new_cal == {"k": 1}

    prims = object.__new__(RoboPaintRLPrimitives)
    prims.sim2real = perturber
    prims.configure_sim2real(cfg, episode_seed=7)
    assert prims.sim2real is None


def test_robopaint_reward_pool_load_balances_and_fails_over() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "scorer_version": "robopaint-v4.1-test",
                    "active": 0,
                    "queued": 0,
                    "scores_completed": 1,
                },
            )
        calls.append(host)
        if host == "b1":
            return httpx.Response(
                503,
                json={
                    "detail": {
                        "kind": "scorer_overloaded",
                        "message": "busy",
                        "retryable": True,
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "reward": 0.42,
                "reward_components": {"lab": 0.42},
                "scorer_version": "robopaint-v4.1-test",
            },
        )

    async def scenario() -> None:
        app = create_pool_app(
            ["http://b1:28570", "http://b2:28571"],
            max_pending=4,
            client_factory=lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ),
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://pool"
            ) as client:
                health = (await client.get("/health")).raise_for_status().json()
                assert health["ok"] is True
                assert health["backends_total"] == 2
                assert health["backends_healthy"] == 2
                assert health["scorer_version"] == "robopaint-v4.1-test"

                parts = {
                    "canvas": ("canvas.png", b"png1", "image/png"),
                    "reference": ("reference.png", b"png2", "image/png"),
                }
                resp = await client.post("/score", files=parts, data={"stage": "1"})
                assert resp.status_code == 200
                assert resp.json()["reward"] == 0.42
                assert "b2" in calls

    asyncio.run(asyncio.wait_for(scenario(), timeout=5.0))


def test_serve_builds_shared_gpu_reward_pool_commands() -> None:
    backend_specs, pool_cmd, _pool_env, pool_url = serve._build_reward_pool_cmds(
        {
            "python": "/reward/bin/python",
            "gpus": [0, 3],
            "pool_port": 28569,
            "backend_base_port": 28570,
            "max_pending": 512,
            "dino_model": "/models/dino",
            "siglip_model": "/models/siglip",
            "local_files_only": True,
        },
        "0.0.0.0",
        {"BASE": "1"},
    )
    assert pool_url == "http://127.0.0.1:28569"
    assert len(backend_specs) == 2
    assert backend_specs[0][0] == "robopaint_reward_0_gpu0"
    assert backend_specs[0][2]["CUDA_VISIBLE_DEVICES"] == "0"
    assert backend_specs[1][0] == "robopaint_reward_1_gpu3"
    assert backend_specs[1][2]["CUDA_VISIBLE_DEVICES"] == "3"
    assert "robots.rl.reward.pool" in pool_cmd
    assert "http://127.0.0.1:28570" in pool_cmd
    assert "http://127.0.0.1:28571" in pool_cmd


def test_router_and_manager_affinity_for_robolab_robodojo_robouniverse() -> None:
    rl_router = SimPoolRouter(environment="robolab", backends=["http://a", "http://b"])
    assert rl_router.cohort_acquire_timeout_s == 5.0
    k_left = rl_router._affinity_key(
        {"task": {"task_name": "stack", "shoulder_camera": "over_shoulder_left_camera"}},
        default_env="robolab",
    )
    k_right = rl_router._affinity_key(
        {"task": {"task_name": "stack", "shoulder_camera": "over_shoulder_right_camera"}},
        default_env="robolab",
    )
    assert k_left != k_right

    rd_router = SimPoolRouter(environment="robodojo", backends=["http://a", "http://b"])
    k_rd1 = rd_router._affinity_key(
        {"task": {"task_name": "pour", "layout": 0, "seed": 1, "random": False}},
        default_env="robodojo",
    )
    k_rd2 = rd_router._affinity_key(
        {"task": {"task_name": "pour", "layout": 0, "seed": 1, "random": True}},
        default_env="robodojo",
    )
    assert k_rd1 != k_rd2

    ru_router = SimPoolRouter(
        environment="robouniverse", backends=["http://a", "http://b"]
    )
    assert (
        ru_router._affinity_key(
            {"task": {"case": "000350_drawer_slide"}}, default_env="robouniverse"
        )
        == "robouniverse:000350_drawer_slide"
    )
    assert (
        _task_affinity_key("robouniverse", {"case": "000350_drawer_slide"})
        == "robouniverse:000350_drawer_slide"
    )
    # Sticky backend selection works for robouniverse even without cohort multi-slot.
    p1 = ru_router._pick_backend(payload={"task": {"case": "000350_drawer_slide"}})
    p2 = ru_router._pick_backend(payload={"task": {"case": "000350_drawer_slide"}})
    assert p1 == p2


def test_robopaint_rejects_multi_slot_and_vram_recognizes_corrupted_scene() -> None:
    with pytest.raises(ValueError, match="slots_per_worker == 1"):
        SimPoolManager(
            environment="robopaint",
            gpus=[],
            num_workers=1,
            sim_python=sys.executable,
            sam3_endpoint=None,
            slots_per_worker=2,
            reward_endpoint="http://127.0.0.1:28569",
        )
    assert is_oom_or_crash_error(
        RuntimeError("RoboLab scene initialization failed; restart the worker")
    )
    assert is_oom_or_crash_error(ValueError("Found zero norm quaternions in `quat`."))
    assert _is_retryable_open_http_error(500, "Found zero norm quaternions")


def test_robodojo_arm_target_clamps_float32_curobo_overshoot() -> None:
    limits = np.array([[[-1.0, 1.0], [-2.0, 2.0]]], dtype=np.float32)
    articulation = SimpleNamespace(data=SimpleNamespace(joint_pos_limits=limits))
    robot = SimpleNamespace(arm_joint_indices=[0, 1])
    env = SimpleNamespace(
        robot_manager=SimpleNamespace(robot_list=[robot], robot_key=[articulation])
    )
    # Tiny float32 overshoot within 1e-4 rad is clamped cleanly.
    clamped = _arm_target(env, robot, [1.00002, -2.00005], env_idx=0)
    assert clamped == [1.0, -2.0]
    # Real out-of-bounds violation beyond 1e-4 rad still raises.
    with pytest.raises(ValueError, match="exceeds articulation joint limits"):
        _arm_target(env, robot, [1.05, 0.0], env_idx=0)


def test_robodojo_set_gripper_short_circuits_noop() -> None:
    called = []
    prims = object.__new__(RoboDojoRLPrimitives)
    prims.env_steps = 5
    prims.env = SimpleNamespace(
        step_joint_trajectory=lambda *a, **k: called.append((a, k)),
        get_motion_state=lambda: {"left_gripper": 0.995},
    )
    prims._native_call = lambda fn, *a, **k: fn(*a, **k)
    res = prims.set_gripper("left", 1.0)
    assert called == []
    assert res.data["status"] == "reached"
    assert res.data["env_steps"] == 0


def test_robolab_default_hold_action_isolates_zero_norm_quaternion() -> None:
    runtime = object.__new__(RoboLabEpisodeRuntime)
    runtime._slot_last_action = {}
    robot = SimpleNamespace(
        body_names=["base_link"],
        joint_names=["finger_joint"],
        data=SimpleNamespace(
            body_pos_w=np.zeros((2, 1, 3), dtype=np.float32),
            body_quat_w=np.zeros((2, 1, 4), dtype=np.float32),  # zero-norm!
            root_pos_w=np.zeros((2, 3), dtype=np.float32),
            root_quat_w=np.zeros((2, 4), dtype=np.float32),  # zero-norm!
            joint_pos=np.zeros((2, 1), dtype=np.float32),
        ),
    )
    env = SimpleNamespace(scene={"robot": robot})
    hold = runtime._default_hold_action(env, 1)
    assert hold.shape == (7,)
    assert np.all(np.isfinite(hold))
