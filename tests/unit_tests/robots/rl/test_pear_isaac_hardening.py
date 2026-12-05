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

"""Unit tests for PEAR-migrated IsaacSim (RoboDojo & RoboLab) runtime hardening."""

from __future__ import annotations

import fcntl
import math
import os
import signal
from types import SimpleNamespace

import numpy as np
import pytest

from robots.rl.pool.isaac_pear import (
    PEAR_ISAAC_KIT_FLAGS,
    configure_cuda_visible_devices,
    launch_isaac_app,
    presize_fd_table,
)
from robots.rl.pool.vram import is_oom_or_crash_error


def test_presize_fd_table_sets_cloexec_sentinel_without_leaking_low_fds() -> None:
    target = 512
    presize_fd_table(target_size=target)
    flags = fcntl.fcntl(target - 1, fcntl.F_GETFD)
    assert flags & fcntl.FD_CLOEXEC


def test_configure_cuda_visible_devices_preserves_mps_uuid(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/mps_gpu4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-12345678-abcd")
    configure_cuda_visible_devices(4)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-12345678-abcd"

    monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-87654321-dcba")
    configure_cuda_visible_devices(2)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-87654321-dcba"

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    configure_cuda_visible_devices(5)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"


def test_launch_isaac_app_preserves_crash_signal_handlers(monkeypatch) -> None:
    shrunk_calls: list[int] = []
    monkeypatch.setattr(
        "robots.rl.pool.isaac_pear.shrink_openexr_pools",
        lambda n=2: shrunk_calls.append(n) or 2,
    )
    prev_abrt = signal.getsignal(signal.SIGABRT)

    class _FakeLauncher:
        def __init__(self, **_kwargs):
            # Simulate IsaacLab AppLauncher attempting to hijack SIGABRT.
            signal.signal(signal.SIGABRT, lambda *_: None)
            self.app = SimpleNamespace(ok=True)

    app = launch_isaac_app(_FakeLauncher, headless=True)
    assert app.ok is True
    assert signal.getsignal(signal.SIGABRT) == prev_abrt
    assert shrunk_calls == [2]


def test_pear_kit_flags_present_in_robolab_and_robodojo() -> None:
    from robots.robodojo.rlinf_env import _COMMON_KIT_FLAGS as rd_flags
    from robots.robolab.episode_server import _COMMON_KIT_FLAGS as rl_flags

    for flag in PEAR_ISAAC_KIT_FLAGS:
        assert flag in rd_flags
        assert flag in rl_flags
    assert "--/exts/omni.kit.renderer.core/present/enabled=false" in rd_flags
    assert "--/exts/omni.kit.renderer.core/present/enabled=false" in rl_flags


def test_robodojo_unstable_and_physx_broken_trigger_pool_retry() -> None:
    assert is_oom_or_crash_error(RuntimeError("UnStableError: All scene Unstable Error!"))
    assert is_oom_or_crash_error(RuntimeError("PhysXBrokenError({0})"))
    assert is_oom_or_crash_error(RuntimeError("RoboLab physics diverged on initial state"))


def test_robodojo_graceful_support_arm_unstable_marks_truncated() -> None:
    from robots.robodojo.rlinf_env import _bind_sorting_demo

    pushed: list[tuple[list[int], list[list[dict]]]] = []
    scene = SimpleNamespace(
        interact=True,
        end_flag=[False],
        success=[True],
        unstable_envs=set(),
        support_arm_action=[[{"support_arm0_joint_state": {"position": [1.0]}}]],
        robot_manager=SimpleNamespace(
            control_manager=SimpleNamespace(
                push=lambda idx, seq: pushed.append((list(idx), list(seq)))
            )
        ),
        query_support_arm_traj=lambda env_idx=0: None,
    )
    scene.check_support_arm_stable = lambda env_idx=0: scene.mark_env_unstable(env_idx)
    scene.apply_target = lambda ctrl, env_idx=0: scene.robot_manager.control_manager.push(
        [env_idx], [[dict(ctrl)]]
    )

    _bind_sorting_demo(scene, eval_seed=0, graceful_unstable=True)
    # Must NOT raise RuntimeError under graceful_unstable=True; marks end_flag & unstable.
    scene.apply_target({"left_arm_joint_state": {"position": [0.0]}}, 0)
    assert len(pushed) == 1
    assert "support_arm0_joint_state" in pushed[0][1][0][0]
    assert 0 in scene._rpent_unstable_slots
    assert 0 in scene.unstable_envs
    assert scene.end_flag[0] is True
    assert scene.success[0] is False


def test_robodojo_rl_primitives_uses_pear_cartesian_and_gripper_fastpath(tmp_path) -> None:
    from robots.rl.envs.robodojo import RoboDojoRLPrimitives
    from rpent.session import EnvState

    calls: list[tuple[str, dict]] = []

    class _PearEnv:
        episode_ended = False

        def coordinate_calibration(self):
            return {
                "coordinate_calibration": {
                    "base_xyz": [0.0, 0.0, 0.74],
                    "base_rotation": np.eye(3).tolist(),
                    "table_top_xyz": [0.3, 0.0, 0.74],
                },
                "tools": {
                    arm: {
                        "offset_in_native_m": [0.155, 0.0, 0.0],
                        "rotation_to_native": np.eye(3).tolist(),
                        "max_jaw_mm": 88.0,
                    }
                    for arm in ("left", "right")
                },
            }

        def get_status(self):
            return {"step": len(calls) * 4, "step_limit": 400, "success": False, "score": 0.25}

        def get_motion_state(self):
            return {
                "left_eef_pose": [0.145, 0.10, 0.84, 1.0, 0.0, 0.0, 0.0],
                "right_eef_pose": [0.145, -0.10, 0.84, 1.0, 0.0, 0.0, 0.0],
                "left_gripper": 0.35,
                "right_gripper": 1.0,
                "targets": {},
            }

        def move_arm_cartesian(self, arm, **kwargs):
            calls.append(("move_arm_cartesian", {"arm": arm, **kwargs}))
            motion = self.get_motion_state()
            # Place measured wrist link so TCP = goal_tcp_world_xyz!
            goal_tcp = np.asarray(kwargs["goal_tcp_world_xyz"])
            motion[f"{arm}_eef_pose"] = [
                float(goal_tcp[0] - 0.155),
                float(goal_tcp[1]),
                float(goal_tcp[2]),
                1.0,
                0.0,
                0.0,
                0.0,
            ]
            return {
                "step_before": 0,
                "step_after": 4,
                "executed_actions": 4,
                "episode_status": {"step": 4, "step_limit": 400, "success": False, "score": 0.5},
                "terminated": False,
                "truncated": False,
                "outcome": "reached",
                "motion_state": motion,
            }

        def move_gripper(self, arm, opening, *, expected_step=None):
            calls.append(("move_gripper", {"arm": arm, "opening": opening, "expected_step": expected_step}))
            motion = self.get_motion_state()
            motion[f"{arm}_gripper"] = 0.28  # Stopped on grasped object
            return {
                "step_before": 4,
                "step_after": 8,
                "executed_actions": 4,
                "episode_status": {"step": 8, "step_limit": 400, "success": False, "score": 0.5},
                "terminated": False,
                "truncated": False,
                "outcome": "stopped",
                "motion_state": motion,
            }

    prim = RoboDojoRLPrimitives(
        env=_PearEnv(),
        sam3_client=None,
        state=EnvState(tmp_path),
        check_cancelled=lambda: None,
    )
    move_res = prim.move_to("left", xyz=[0.35, 0.10, 0.12], orientation_rpy=[0.0, 0.0, 0.0])
    assert move_res.data["status"] == "reached"
    assert move_res.data["env_steps"] == 4
    assert prim.progress() == pytest.approx(0.5)

    grip_res = prim.set_gripper("left", 0.0)
    assert grip_res.data["status"] == "partial"
    assert grip_res.data["opening"] == pytest.approx(0.28)
    assert grip_res.data["env_steps"] == 4
    assert [c[0] for c in calls] == ["move_arm_cartesian", "move_gripper"]


def test_robolab_straight_elbow_damping_and_divergence_guard(monkeypatch) -> None:
    pytest.importorskip("torch")
    from robots.robolab import episode_server as rl_srv

    ik_params = {"lambda_val": 0.01}
    joint_pos = np.array([[0.0, 0.0, 0.0, -0.4, 0.0]], dtype=np.float64)  # elbow > -1.0 (straight!)
    body_pos = np.zeros((1, 4, 3), dtype=np.float64)
    body_pos[0, 1] = [0.4, 0.0, 0.3]
    body_pos[0, 2] = [0.53, 0.04, 0.3]
    body_pos[0, 3] = [0.53, -0.04, 0.3]
    body_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (1, 4, 1))

    robot = SimpleNamespace(
        body_names=["panda_link0", "base_link", "left_inner_finger", "right_inner_finger"],
        joint_names=["j1", "j2", "j3", "panda_joint4", "finger_joint"],
        cfg=SimpleNamespace(spawn=SimpleNamespace(usd_path="/fake/robot.usd")),
        data=SimpleNamespace(
            body_pos_w=body_pos,
            body_quat_w=body_quat,
            joint_pos=joint_pos,
            root_pos_w=np.zeros((1, 3)),
            root_quat_w=np.array([[1.0, 0.0, 0.0, 0.0]]),
        ),
    )

    step_calls = 0

    def _step(_act):
        nonlocal step_calls
        step_calls += 1
        if step_calls == 2:
            # Corrupt passive finger quaternion to zero-norm/NaN on 2nd step!
            body_quat[0, 2] = [0.0, 0.0, 0.0, 0.0]

    env = SimpleNamespace(
        device="cpu",
        scene={
            "robot": robot,
            "over_shoulder_left_camera": SimpleNamespace(
                data=SimpleNamespace(output={"rgb": np.zeros((1, 4, 4, 3), dtype=np.uint8)})
            ),
            "wrist_cam": SimpleNamespace(
                data=SimpleNamespace(output={"rgb": np.zeros((1, 4, 4, 3), dtype=np.uint8)})
            ),
        },
        cfg=SimpleNamespace(scene=SimpleNamespace(wrist_cam=SimpleNamespace())),
        unwrapped=SimpleNamespace(
            action_manager=SimpleNamespace(
                get_term=lambda _name: SimpleNamespace(
                    cfg=SimpleNamespace(controller=SimpleNamespace(ik_params=ik_params))
                )
            )
        ),
        get_env_results=lambda: {0: {"success": None}},
        step=_step,
    )

    monkeypatch.setattr(rl_srv, "_pad_offsets", lambda _p: np.zeros((2, 3)))
    monkeypatch.setattr(rl_srv, "_table_top", lambda _e, slot_id=0: np.zeros(3))
    monkeypatch.setattr(
        rl_srv,
        "_prim",
        lambda *_a, **_kw: SimpleNamespace(
            GetParent=lambda: SimpleNamespace(GetName=lambda: "base_link")
        ),
    )
    import sys as _sys

    fake_pxr = SimpleNamespace(
        UsdGeom=SimpleNamespace(
            Xformable=lambda _w: SimpleNamespace(GetLocalTransformation=lambda: np.eye(4))
        )
    )
    monkeypatch.setitem(_sys.modules, "pxr", fake_pxr)

    facade = rl_srv.RoboLabEpisodeEnvFacade(
        env,
        "Pick banana",
        {"max_episode_steps": 50},
    )
    # Step 1 with elbow=-0.4 (> -1.0) sets straight-elbow damping 0.05!
    s1 = facade.step_to([0.4, 0.0, 0.3], [1.0, 0.0, 0.0, 0.0], 1.0, expected_step=0)
    assert ik_params["lambda_val"] == pytest.approx(0.05)
    assert s1["status"]["truncated"] is False

    # Bent elbow (-1.8 <= -1.0) restores nominal damping 0.01, and zero-norm quat
    # on step 2 cleanly truncates as physics_diverged instead of crashing!
    joint_pos[0, 3] = -1.8
    s2 = facade.step_to([0.4, 0.0, 0.3], [1.0, 0.0, 0.0, 0.0], 1.0, expected_step=1)
    assert ik_params["lambda_val"] == pytest.approx(0.01)
    assert s2["status"]["truncated"] is True
    assert s2["status"]["success"] is False
    assert s2["status"]["env_end_reason"] == "physics_diverged"
    assert np.isfinite(s2["flange_quaternion_wxyz"]).all()
    assert math.isclose(float(np.linalg.norm(s2["flange_quaternion_wxyz"])), 1.0)


def test_prepare_isaac_worker_cache_isolates_portable_kit_and_shader_dirs(tmp_path) -> None:
    from robots.rl.pool.isaac_pear import (
        find_nvidia_vulkan_icd,
        find_venv_nvrtc,
        prepare_isaac_worker_cache,
        venv_has_isaaclab,
    )

    tpl = tmp_path / "template"
    (tpl / "kit").mkdir(parents=True)
    (tpl / "kit" / "psodb.bin").write_bytes(b"warmed-pso")
    (tpl / "glcache").mkdir(parents=True)
    (tpl / "glcache" / "shader.bin").write_bytes(b"warmed-gl")
    (tpl / ".ready").write_text("ok\n")
    (tpl / "xdg_runtime").mkdir(mode=0o700)
    (tpl / "xdg_runtime" / "stale.sock").write_text("stale")

    wdir = tmp_path / "worker-0"
    env_map = prepare_isaac_worker_cache(tpl, wdir)
    assert (wdir / "kit" / "psodb.bin").read_bytes() == b"warmed-pso"
    assert (wdir / "glcache" / "shader.bin").read_bytes() == b"warmed-gl"
    assert not (wdir / ".ready").exists()
    assert not (wdir / "xdg_runtime" / "stale.sock").exists()
    assert (wdir / "xdg_runtime").stat().st_mode & 0o777 == 0o700
    assert env_map["RPENT_ISAAC_PORTABLE_ROOT"] == str(wdir / "kit")
    assert env_map["__GL_SHADER_DISK_CACHE_PATH"] == str(wdir / "glcache")

    # Fake venv layout check (preserves symlinked bin/python parent path).
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    py_exe = venv / "bin" / "python"
    py_exe.write_text("#!/bin/sh\n")
    site = venv / "lib" / "python3.11" / "site-packages"
    (site / "isaaclab").mkdir(parents=True)
    nvrtc = site / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so.12"
    nvrtc.parent.mkdir(parents=True)
    nvrtc.write_bytes(b"nvrtc")
    assert venv_has_isaaclab(str(py_exe)) is True
    assert find_venv_nvrtc(str(py_exe)) == str(nvrtc)

    fake_icd = tmp_path / "nvidia_icd.json"
    fake_icd.write_text("{}")
    assert find_nvidia_vulkan_icd((tmp_path / "missing.json", fake_icd)) == str(fake_icd)


def test_faulted_nvml_gpu_compacts_to_cuda_ordinals(monkeypatch) -> None:
    import subprocess as _sp

    from robots.rl.pool import isaac_pear
    from robots.rl.pool.vram import _GpuVramMonitor

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(isaac_pear.shutil, "which", lambda _cmd: "/usr/bin/fake")
    smi_uuids = "\n".join(
        [
            "0, GPU-000, 0",
            "1, GPU-111, 12",
            "2, GPU-DEAD, [N/A]",
            "3, GPU-333, 0",
        ]
    )
    monkeypatch.setattr(_sp, "check_output", lambda *_a, **_kw: smi_uuids)
    assert isaac_pear.query_gpu_uuids() == {
        0: "GPU-000",
        1: "GPU-111",
        2: "GPU-333",
    }
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert isaac_pear.query_gpu_uuids() == {
        0: "GPU-333",
        1: "GPU-000",
    }
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    mon = _GpuVramMonitor()
    mon._nvml_failed = True
    smi_mem = "\n".join(
        [
            "0, 80000, 0",
            "1, 75000, 5",
            "2, 81072, [N/A]",
            "3, 64000, 0",
        ]
    )
    monkeypatch.setattr(
        _sp,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=smi_mem),
    )
    assert mon._query_nvidia_smi_sync() == {
        0: 80000.0,
        1: 75000.0,
        2: 64000.0,
    }


def test_robodojo_nonfinite_physx_divergence_truncates_and_recycles_worker(
    monkeypatch, tmp_path
) -> None:
    """PhysX NaN poses in RoboDojo must truncate cleanly with cached finite state and recycle on close."""
    import sys

    if "robodojo_runtime.bridge" not in sys.modules:
        monkeypatch.setitem(sys.modules, "robodojo_runtime", SimpleNamespace())
        monkeypatch.setitem(
            sys.modules,
            "robodojo_runtime.bridge",
            SimpleNamespace(_control_info_from_action=lambda *_a, **_k: {}),
        )
    from robots.rl.envs.robodojo import RoboDojoRLPrimitives
    from robots.rl.pool.vram import is_oom_or_crash_error
    from robots.robodojo import rlinf_env as rd_mod
    from robots.robolab.episode_server import RoboLabEpisodeRuntime
    from rpent.session import EnvState

    with pytest.raises(ValueError, match="slots_per_worker == 1"):
        rd_mod.RoboDojoEpisodeRuntime(cuda_device=None, slots_per_worker=2)
    with pytest.raises(ValueError, match="slots_per_worker == 1"):
        RoboLabEpisodeRuntime(cuda_device=None, slots_per_worker=2)

    finite_motion = {
        "left_eef_pose": [0.30, 0.20, 0.15, 1.0, 0.0, 0.0, 0.0],
        "right_eef_pose": [0.30, -0.20, 0.15, 1.0, 0.0, 0.0, 0.0],
        "left_gripper": 1.0,
        "right_gripper": 1.0,
        "left_jaw_mm": 88.0,
        "right_jaw_mm": 88.0,
        "targets": {
            "left_arm_joint_state": [0.0] * 6,
            "right_arm_joint_state": [0.0] * 6,
            "left_ee_joint_state": [1.0],
            "right_ee_joint_state": [1.0],
        },
    }
    diverged = {"flag": False}

    def _fake_motion_state(_env, env_idx=0):
        del env_idx
        if diverged["flag"]:
            raise ValueError("eef pose must be finite with shape (7,)")
        return finite_motion

    monkeypatch.setattr(rd_mod, "_motion_state", _fake_motion_state)
    monkeypatch.setattr(rd_mod, "_read_robodojo_progress_score", lambda _e, _s: 0.25)

    runtime = object.__new__(rd_mod.RoboDojoEpisodeRuntime)
    runtime.device = 0
    runtime._render_quality = "fast"
    runtime._slots_per_worker = 1
    runtime._render_dirty = False
    runtime._scene_failed = False
    runtime._diverged = False
    runtime._last_finite_motion = dict(finite_motion)
    runtime._active_session = "s1"

    fake_robot = SimpleNamespace(
        robot_name="left",
        gripper_scale=(0.0, 0.044),
        gripper_move={"sign": 1},
    )
    monkeypatch.setattr(rd_mod, "_motion_robot", lambda _e, _a: fake_robot)

    fake_env = SimpleNamespace(
        take_action_cnt=[0],
        step_lim=400,
        end_flag=[False],
        success=[False],
        _rpent_unstable_slots=set(),
        unstable_envs=set(),
        is_success=lambda env_idx=0: False,
        robot_manager=SimpleNamespace(
            get_real_endpose=lambda *_a, **_k: [
                np.array([np.nan, 0.2, 0.15, 1.0, 0.0, 0.0, 0.0])
                if diverged["flag"]
                else np.array([0.30, 0.20, 0.15, 1.0, 0.0, 0.0, 0.0])
            ]
        ),
    )
    runtime._env = fake_env

    slot_env = rd_mod.RoboDojoSlotEnv(
        runtime,
        slot_id=0,
        meta={"task": "stack_bowls_random", "layout": 0, "seed": 0},
    )
    monkeypatch.setattr(
        slot_env,
        "coordinate_calibration",
        lambda: {
            "coordinate_calibration": {
                "base_xyz": [0.0, 0.0, 0.0],
                "base_rotation": np.eye(3).tolist(),
                "table_top_xyz": [0.35, 0.0, 0.0],
            },
            "tools": {
                "left": {
                    "offset_in_native_m": [0.0, 0.0, 0.0],
                    "rotation_to_native": np.eye(3).tolist(),
                    "max_jaw_mm": 88.0,
                },
                "right": {
                    "offset_in_native_m": [0.0, 0.0, 0.0],
                    "rotation_to_native": np.eye(3).tolist(),
                    "max_jaw_mm": 88.0,
                },
            },
        },
    )

    prim = RoboDojoRLPrimitives(
        env=slot_env,
        sam3_client=None,
        state=EnvState(tmp_path),
        check_cancelled=lambda: None,
    )
    # Trigger PhysX NaN transform divergence mid-episode!
    diverged["flag"] = True
    move_res = prim.move_to("left", xyz=[0.35, 0.10, 0.12], orientation_rpy=[0.0, 0.0, 0.0])
    assert move_res.data["stop_reason"] == "episode_end"
    assert prim.infrastructure_error is None

    # Subsequent RLToolkit.get_env_state() -> robot_state() MUST return finite cached pose without raising!
    rstate = prim.robot_state()
    assert prim.infrastructure_error is None
    assert np.isfinite(rstate["left"]["pose"]["xyz"]).all()
    assert prim.terminal_flags({}) == {"terminated": False, "truncated": True}

    # Closing the slot MUST mark the diverged worker for recycle!
    with pytest.raises(RuntimeError, match="restart the worker") as exc_info:
        runtime.close_slot("s1")
    assert is_oom_or_crash_error(exc_info.value)


def test_sim_pool_manager_bounded_open_and_execute_rpc_timeouts() -> None:
    """Hung Vulkan/Kit RPCs must time out quickly, kill/replace the worker, and fail over on open."""
    import asyncio
    import sys

    from robots.rl.pool.manager import SimPoolManager, _WorkerHandle
    from robots.rl.pool.vram import SimPoolCapacityError

    async def _run() -> None:
        mgr = SimPoolManager(
            environment="robodojo",
            gpus=[0, 1],
            num_workers=2,
            sim_python=sys.executable,
            sam3_endpoint=None,
            open_rpc_timeout_s=0.05,
            execute_rpc_timeout_s=0.05,
            open_oom_retries=1,
            open_oom_backoff_s=0.0,
        )
        replaced: list[int] = []

        async def _fake_replace(handle: _WorkerHandle) -> None:
            handle.replaced = True
            replaced.append(handle.worker_id)

        mgr._replace_worker = _fake_replace  # type: ignore[method-assign]

        def _make_worker(wid: int, gpu: int, rpc_fn):
            proc = SimpleNamespace(
                poll=lambda: None, pid=1000 + wid, kill=lambda: None, wait=lambda timeout=5: 0
            )
            w = _WorkerHandle(
                worker_id=wid,
                gpu=gpu,
                proc=proc,
                reader=None,  # type: ignore[arg-type]
                writer=SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
            )
            w.rpc = rpc_fn  # type: ignore[method-assign]
            mgr._workers.add(w)
            mgr._idle.put_nowait(w)
            return w

        async def _hung_rpc(_payload):
            await asyncio.sleep(10.0)
            return {}

        exec_hang = {"on": False}

        async def _healthy_then_hung_rpc(payload):
            if payload["op"] == "open":
                return {"instruction": "ok"}
            if exec_hang["on"]:
                await asyncio.sleep(10.0)
            return {"done": False}

        # Worker 0 on GPU 0 hangs on open; Worker 1 on GPU 1 succeeds!
        # Provide higher free VRAM on GPU 0 so Worker 0 is picked first, then avoided on retry.
        mgr._vram_monitor = SimpleNamespace(  # type: ignore[assignment]
            get_free_mib=lambda: asyncio.sleep(0, result={0: 70000.0, 1: 60000.0}),
            invalidate=lambda: None,
            shutdown=lambda: None,
        )
        _make_worker(0, 0, _hung_rpc)
        _make_worker(1, 1, _healthy_then_hung_rpc)

        try:
            opened = await mgr.open_session({"task": {"task_name": "build_tower"}})
            sid = opened["session_id"]
            assert opened["instruction"] == "ok"
            assert replaced == [0]
            assert mgr._oom_retries == 1

            # Now simulate Vulkan fence hang during execute on Worker 1 -> fast SimPoolCapacityError + replace!
            exec_hang["on"] = True
            with pytest.raises(SimPoolCapacityError, match="execute RPC timed out"):
                await mgr.execute(sid, "execute_actions", {"actions": []})
            await asyncio.sleep(0.02)
            assert replaced == [0, 1]
        finally:
            mgr._workers.clear()
            await mgr.shutdown()

    asyncio.run(_run())


def test_robotwin_camera_optimizations_prevent_map_base_at_on_crazy_random_light(
    monkeypatch,
) -> None:
    """Filtering static_camera_list to head_camera prevents SAPIEN _Map_base::at on front_camera."""
    import sys

    if "rlinf.envs.sim.robotwin.robotwin_env" not in sys.modules:
        fake_rlinf = SimpleNamespace()
        monkeypatch.setitem(sys.modules, "rlinf", fake_rlinf)
        monkeypatch.setitem(sys.modules, "rlinf.envs", fake_rlinf)
        monkeypatch.setitem(sys.modules, "rlinf.envs.sim", fake_rlinf)
        monkeypatch.setitem(sys.modules, "rlinf.envs.sim.robotwin", fake_rlinf)
        monkeypatch.setitem(
            sys.modules,
            "rlinf.envs.sim.robotwin.robotwin_env",
            SimpleNamespace(RoboTwinEnv=object),
        )
    from robots.robotwin.rlinf_env import (
        _apply_task_camera_optimizations,
        _deferred_task_render,
    )

    class _FakeSapienCam:
        def __init__(self, name: str) -> None:
            self.name = name
            self.near = 0.1
            self._taken = False

        def take_picture(self) -> None:
            self._taken = True

        def get_picture(self, channel: str) -> np.ndarray:
            assert channel == "Color"
            if not self._taken:
                raise IndexError("_Map_base::at")
            return np.zeros((4, 4, 4), dtype=np.float32)

    left_cam = _FakeSapienCam("left_camera")
    right_cam = _FakeSapienCam("right_camera")
    head_cam = _FakeSapienCam("head_camera")
    front_cam = _FakeSapienCam("front_camera")

    cameras = SimpleNamespace(
        collect_wrist_camera=True,
        collect_head_camera=True,
        left_camera=left_cam,
        right_camera=right_cam,
        static_camera_list=[front_cam, head_cam],
        static_camera_name=["front_camera", "head_camera"],
        static_camera_config=[{"w": 640}, {"w": 512}],
        head_camera_id=1,
    )

    def _native_update_picture() -> None:
        left_cam.take_picture()
        right_cam.take_picture()
        for cam in cameras.static_camera_list:
            cam.take_picture()

    def _native_get_rgba() -> dict:
        out = {
            "left_camera": left_cam.get_picture("Color"),
            "right_camera": right_cam.get_picture("Color"),
        }
        for cam, name in zip(cameras.static_camera_list, cameras.static_camera_name):
            out[name] = cam.get_picture("Color")
        return out

    cameras.update_picture = _native_update_picture
    cameras.get_rgba = _native_get_rgba

    updates = {"render": 0, "obs": 0}
    task = SimpleNamespace(
        cameras=cameras,
        eval_video_path=None,
        render_freq=0,
        crazy_random_light=True,
        _update_render=lambda: updates.__setitem__("render", updates["render"] + 1),
        get_obs=lambda: (
            updates.__setitem__("obs", updates["obs"] + 1),
            cameras.update_picture(),
            cameras.get_rgba(),
        ),
    )

    _apply_task_camera_optimizations(task, render_quality="fast")
    assert left_cam.near == pytest.approx(0.01)
    assert right_cam.near == pytest.approx(0.01)
    assert cameras.static_camera_name == ["head_camera"]
    assert cameras.static_camera_config == [{"w": 512}]
    assert cameras.head_camera_id == 0

    # Even when get_obs() is invoked directly, front_camera is untouched (no _Map_base::at)!
    task.get_obs()
    assert head_cam._taken is True
    assert front_cam._taken is False

    # Under _deferred_task_render(enabled=True) with crazy_random_light=True,
    # _update_render still runs (preserving RNG) while mid-step get_obs() is suppressed!
    with _deferred_task_render(task, enabled=True):
        task._update_render()
        task.get_obs()
    assert updates["render"] == 1
    assert updates["obs"] == 1


def test_sim_pool_manager_max_concurrent_opens_gates_burst_without_limiting_active_sessions() -> None:
    """max_concurrent_opens throttles simultaneous open RPCs while keeping all opened sessions active."""
    import asyncio
    import sys

    from robots.rl.pool.manager import SimPoolManager, _WorkerHandle

    async def _run() -> None:
        mgr = SimPoolManager(
            environment="libero",
            gpus=[0],
            num_workers=6,
            sim_python=sys.executable,
            sam3_endpoint=None,
            max_concurrent_opens=2,
        )
        mgr._vram_monitor = SimpleNamespace(  # type: ignore[assignment]
            get_free_mib=lambda: asyncio.sleep(0, result={0: 70000.0}),
            invalidate=lambda: None,
            shutdown=lambda: None,
        )
        inflight_opens = 0
        peak_inflight_opens = 0

        async def _slow_open_rpc(payload):
            nonlocal inflight_opens, peak_inflight_opens
            if payload["op"] == "open":
                inflight_opens += 1
                peak_inflight_opens = max(peak_inflight_opens, inflight_opens)
                await asyncio.sleep(0.03)
                inflight_opens -= 1
                return {"instruction": "ok"}
            return {"done": True}

        for wid in range(6):
            proc = SimpleNamespace(
                poll=lambda: None, pid=2000 + wid, kill=lambda: None, wait=lambda timeout=5: 0
            )
            w = _WorkerHandle(
                worker_id=wid,
                gpu=0,
                proc=proc,
                reader=None,  # type: ignore[arg-type]
                writer=SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
            )
            w.rpc = _slow_open_rpc  # type: ignore[method-assign]
            mgr._workers.add(w)
            mgr._idle.put_nowait(w)

        try:
            opened = await asyncio.gather(
                *(mgr.open_session({"task": {"suite": "libero_goal", "task": i}}) for i in range(6))
            )
            assert len(opened) == 6
            assert peak_inflight_opens == 2
            assert mgr.health()["active_sessions"] == 6
        finally:
            mgr._workers.clear()
            await mgr.shutdown()

    asyncio.run(_run())


def test_sim_pool_manager_max_concurrent_opens_prevents_phantom_vram_waits_and_queued_cancel_worker_kill() -> None:
    """Queued opens must not accumulate phantom _pending_vram or kill idle single-slot workers on cancel."""
    import asyncio
    import sys

    from robots.rl.pool.manager import SimPoolManager, _WorkerHandle

    async def _run_vram_burst() -> None:
        mgr = SimPoolManager(
            environment="maniskill",
            gpus=[0],
            num_workers=6,
            sim_python=sys.executable,
            sam3_endpoint=None,
            max_concurrent_opens=2,
            min_free_vram_gb=2.0,
            open_est_vram_gb=1.0,
            open_vram_wait_timeout_s=0.05,
        )
        mgr._vram_monitor = SimpleNamespace(  # type: ignore[assignment]
            get_free_mib=lambda: asyncio.sleep(0, result={0: 4096.0}),
            invalidate=lambda: None,
            shutdown=lambda: None,
        )

        async def _slow_open(payload):
            if payload["op"] == "open":
                await asyncio.sleep(0.04)
                return {"instruction": "ok"}
            return {"done": True}

        for wid in range(6):
            proc = SimpleNamespace(
                poll=lambda: None, pid=3000 + wid, kill=lambda: None, wait=lambda timeout=5: 0
            )
            w = _WorkerHandle(
                worker_id=wid,
                gpu=0,
                proc=proc,
                reader=None,  # type: ignore[arg-type]
                writer=SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
            )
            w.rpc = _slow_open  # type: ignore[method-assign]
            mgr._workers.add(w)
            mgr._idle.put_nowait(w)

        try:
            opened = await asyncio.gather(
                *(mgr.open_session({"task": {"id": i}}) for i in range(6))
            )
            assert len(opened) == 6
            assert mgr.health()["vram_waits"] == 0
        finally:
            mgr._workers.clear()
            await mgr.shutdown()

    async def _run_queued_cancel() -> None:
        mgr = SimPoolManager(
            environment="robolab",
            gpus=[0],
            num_workers=2,
            slots_per_worker=1,
            sim_python=sys.executable,
            sam3_endpoint=None,
            max_concurrent_opens=1,
        )
        mgr._vram_monitor = SimpleNamespace(  # type: ignore[assignment]
            get_free_mib=lambda: asyncio.sleep(0, result={0: 70000.0}),
            invalidate=lambda: None,
            shutdown=lambda: None,
        )
        replaced: list[int] = []

        async def _fake_replace(w):
            w.replaced = True
            replaced.append(w.worker_id)

        mgr._replace_worker = _fake_replace  # type: ignore[method-assign]

        async def _slow_open(payload):
            if payload["op"] == "open":
                await asyncio.sleep(0.06)
                return {"instruction": "ok"}
            return {"done": True}

        for wid in range(2):
            proc = SimpleNamespace(
                poll=lambda: None, pid=4000 + wid, kill=lambda: None, wait=lambda timeout=5: 0
            )
            w = _WorkerHandle(
                worker_id=wid,
                gpu=0,
                proc=proc,
                reader=None,  # type: ignore[arg-type]
                writer=SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
            )
            w.rpc = _slow_open  # type: ignore[method-assign]
            mgr._workers.add(w)
            mgr._idle.put_nowait(w)

        try:
            t1 = asyncio.create_task(mgr.open_session({"task": {"id": 1}}))
            await asyncio.sleep(0.01)
            t2 = asyncio.create_task(mgr.open_session({"task": {"id": 2}}))
            await asyncio.sleep(0.01)
            t2.cancel()
            try:
                await t2
            except asyncio.CancelledError:
                pass
            await t1
            await asyncio.sleep(0.01)
            assert replaced == []
            assert mgr._idle.qsize() == 1
        finally:
            mgr._workers.clear()
            await mgr.shutdown()

    asyncio.run(_run_vram_burst())
    asyncio.run(_run_queued_cancel())


def test_sim_pool_close_all_sessions_releases_orphan_sessions_in_manager_and_router() -> None:
    """POST /sessions/close_all drains orphan sessions cleanly on both SimPoolManager and SimPoolRouter."""
    import asyncio
    import sys

    import httpx

    from robots.rl.pool.http_app import create_app, create_router_app
    from robots.rl.pool.manager import SimPoolManager, _WorkerHandle
    from robots.rl.pool.router import SimPoolRouter

    async def _run() -> None:
        mgr = SimPoolManager(
            environment="libero",
            gpus=[0],
            num_workers=3,
            sim_python=sys.executable,
            sam3_endpoint=None,
        )
        mgr._vram_monitor = SimpleNamespace(  # type: ignore[assignment]
            get_free_mib=lambda: asyncio.sleep(0, result={0: 70000.0}),
            invalidate=lambda: None,
            shutdown=lambda: None,
        )

        async def _fake_rpc(payload):
            if payload["op"] == "open":
                return {"instruction": "ok"}
            return {"done": True}

        for wid in range(3):
            proc = SimpleNamespace(
                poll=lambda: None, pid=5000 + wid, kill=lambda: None, wait=lambda timeout=5: 0
            )
            w = _WorkerHandle(
                worker_id=wid,
                gpu=0,
                proc=proc,
                reader=None,  # type: ignore[arg-type]
                writer=SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
            )
            w.rpc = _fake_rpc  # type: ignore[method-assign]
            mgr._workers.add(w)
            mgr._idle.put_nowait(w)

        app = create_app(mgr)
        backend_transport = httpx.ASGITransport(app=app)
        router = SimPoolRouter(environment="libero", backends=["http://backend"])
        router._client = httpx.AsyncClient(transport=backend_transport)
        router._capacity = {"http://backend": 3}
        router_app = create_router_app(router)
        router_transport = httpx.ASGITransport(app=router_app)

        try:
            async with httpx.AsyncClient(
                transport=router_transport, base_url="http://router"
            ) as client:
                r1 = await client.post(
                    "/sessions/open", json={"task": {"suite": "libero_goal", "task": 0}}
                )
                r2 = await client.post(
                    "/sessions/open", json={"task": {"suite": "libero_goal", "task": 1}}
                )
                assert r1.status_code == 200
                assert r2.status_code == 200
                h_before = (await client.get("/health")).json()
                assert h_before["active_sessions"] == 2
                assert h_before["workers_idle"] == 1
                assert router._reserved["http://backend"] == 2

                reset = (await client.post("/sessions/close_all", json={})).json()
                assert reset["closed"] == 2
                assert reset["active_sessions"] == 0
                assert reset["workers_idle"] == 3
                assert reset["workers_total"] == 3
                assert router._reserved["http://backend"] == 0
                assert len(router._sessions) == 0
        finally:
            await router.shutdown()
            mgr._workers.clear()
            await mgr.shutdown()

    asyncio.run(_run())

