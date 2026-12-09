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

"""Unit tests for RoboLab & RoboUniverse VRAM, RTX fast rendering, and GRPO isolation."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robots.rl.envs.registry import RoboLabBackend, get_env_spec
from robots.rl.pool.isaac_pear import prepare_isaac_worker_cache
from robots.rl.pool.manager import SimPoolManager, _robolab_case_key, _WorkerHandle
from robots.rl.pool.router import SimPoolRouter, _is_cohort_busy_503
from robots.rl.robouniverse.runtime import (
    _FAST_DISABLED_BOOL_SETTINGS,
    _SINGLE_SCENE_PHYSX_GPU_CAPACITIES,
    _SITECUSTOMIZE_CODE,
    _FastCarbSettingsProxy,
    _resolve_robouniverse_scratch_dir,
)
from robots.rl.robouniverse.runtime import (
    _FAST_KIT_FLAGS as RU_FAST_KIT_FLAGS,
)
from robots.robolab.episode_server import (
    _FAST_KIT_FLAGS as RL_FAST_KIT_FLAGS,
)
from robots.robolab.episode_server import (
    _SINGLE_ENV_PHYSX_CAPACITIES,
    RoboLabEpisodeRuntime,
    _apply_fast_render_cfg,
    _apply_single_env_physx_cfg,
    resolve_robolab_shoulder_camera,
)
from tools.rl.stage_shm import rewrite_staged_venv


def test_robolab_single_env_physx_shrinks_1gib_buffers_without_touching_solver() -> None:
    physx = SimpleNamespace(
        gpu_temp_buffer_capacity=2**30,
        gpu_heap_capacity=2**30,
        gpu_collision_stack_size=2**30,
        gpu_max_rigid_contact_count=2**23,
        gpu_max_rigid_patch_count=5 * 2**15,
        gpu_found_lost_pairs_capacity=2**21,
        gpu_found_lost_aggregate_pairs_capacity=2**25,
        gpu_total_aggregate_pairs_capacity=2**21,
        gpu_max_soft_body_contacts=2**20,
        gpu_max_particle_contacts=2**20,
        gpu_max_num_partitions=8,
        solver_type=1,
        bounce_threshold_velocity=0.2,
        friction_offset_threshold=0.04,
        enable_stabilization=True,
    )
    cfg = SimpleNamespace(
        scene=SimpleNamespace(num_envs=1),
        sim=SimpleNamespace(physx=physx),
    )
    _apply_single_env_physx_cfg(cfg)
    for attr, expected_cap in _SINGLE_ENV_PHYSX_CAPACITIES.items():
        assert getattr(physx, attr) == expected_cap
    # Solver accuracy parameters must stay 100% untouched.
    assert physx.solver_type == 1
    assert physx.bounce_threshold_velocity == pytest.approx(0.2)
    assert physx.friction_offset_threshold == pytest.approx(0.04)
    assert physx.enable_stabilization is True

    # Already-smaller buffer capacities must never be inflated, and num_envs > 1 is untouched.
    small_physx = SimpleNamespace(gpu_heap_capacity=2**20)
    _apply_single_env_physx_cfg(
        SimpleNamespace(
            scene=SimpleNamespace(num_envs=1),
            sim=SimpleNamespace(physx=small_physx),
        )
    )
    assert small_physx.gpu_heap_capacity == 2**20

    multi_physx = SimpleNamespace(gpu_heap_capacity=2**30)
    _apply_single_env_physx_cfg(
        SimpleNamespace(
            scene=SimpleNamespace(num_envs=16),
            sim=SimpleNamespace(physx=multi_physx),
        )
    )
    assert multi_physx.gpu_heap_capacity == 2**30


def test_robolab_fast_render_cfg_preserves_nrd_denoiser_and_shrinks_dlss_and_viewer() -> None:
    assert not any("texturestreaming" in f.lower() for f in RL_FAST_KIT_FLAGS)
    render_cfg = SimpleNamespace(
        rendering_mode=None,
        dlss_mode=1,
        enable_dl_denoiser=True,
        enable_dlssg=True,
        enable_global_illumination=True,
        enable_reflections=True,
        enable_ambient_occlusion=True,
        enable_shadows=True,
    )
    viewer_cfg = SimpleNamespace(resolution=(1280, 720))
    cfg = SimpleNamespace(
        sim=SimpleNamespace(render=render_cfg),
        viewer=viewer_cfg,
    )
    _apply_fast_render_cfg(cfg)
    assert render_cfg.rendering_mode == "balanced"
    assert render_cfg.dlss_mode == 0
    assert type(render_cfg.dlss_mode) is int
    assert render_cfg.enable_dl_denoiser is True
    assert render_cfg.enable_global_illumination is True
    assert render_cfg.enable_dlssg is False
    assert render_cfg.enable_reflections is False
    assert render_cfg.enable_ambient_occlusion is False
    assert render_cfg.enable_shadows is True
    assert viewer_cfg.resolution == (64, 64)


def test_robolab_reset_scene_restores_ik_lambda_and_resets_recorders() -> None:
    rt = RoboLabEpisodeRuntime.__new__(RoboLabEpisodeRuntime)
    rt._defer_render = False
    rt._render_dirty = False
    rt._slot_diverged = {0}
    rt._slot_last_action = {0: "stale"}  # type: ignore[dict-item]
    calls: list[tuple[str, Any]] = []
    ik_params = {"lambda_val": 0.25}
    term_cfg = SimpleNamespace(controller=SimpleNamespace(ik_params=ik_params))
    fake_env = SimpleNamespace(
        reset_eval_state=lambda: calls.append(("reset_eval_state", None)),
        reset=lambda seed=None: calls.append(("reset", seed)),
        action_manager=SimpleNamespace(
            get_term=lambda name: SimpleNamespace(cfg=term_cfg)
            if name == "arm_action"
            else None
        ),
        recorder_manager=SimpleNamespace(
            clear=lambda: calls.append(("recorder_clear", None)),
            _terms={
                "subtask": SimpleNamespace(
                    subtask_state_machines=[
                        SimpleNamespace(
                            subtasks=[1, 2],
                            reset=lambda: calls.append(("sm_reset", None)),
                        )
                    ],
                    reset=lambda env_ids=None: calls.append(
                        ("subtask_reset", list(env_ids or []))
                    ),
                    infos=[{"score": 0.8}],
                    _final_infos=[{"score": 0.8}],
                )
            },
        ),
    )
    rt._scene = fake_env

    rt._reset_scene(42)

    assert ik_params["lambda_val"] == pytest.approx(0.01)
    assert ("recorder_clear", None) in calls
    assert ("reset_eval_state", None) in calls
    assert ("reset", 42) in calls
    assert ("subtask_reset", [0]) in calls
    assert fake_env.recorder_manager._terms["subtask"].infos[0]["score"] == 0.0
    assert rt._slot_diverged == set()
    assert rt._slot_last_action == {}
    assert rt._render_dirty is True


def test_robolab_backend_exposes_retained_case_and_evict_idle() -> None:
    spec = get_env_spec("robolab")
    min_gb, est_gb = spec.default_vram_policy_gb
    assert 0 < est_gb <= min_gb <= 5.0

    rt = RoboLabEpisodeRuntime.__new__(RoboLabEpisodeRuntime)
    rt._scene = object()
    rt._scene_key = (
        "BananaInBowlTask",
        "over_shoulder_right_camera",
        640,
        360,
        False,
    )
    rt._scene_failed = False
    rt._slot_diverged = set()
    teardowns: list[bool] = []
    rt._release_scene = lambda: (
        teardowns.append(True),
        setattr(rt, "_scene", None),
        setattr(rt, "_scene_key", None),
    )

    backend = RoboLabBackend()
    backend._runtime = rt
    assert backend.retained_case == "robolab:BananaInBowlTask:over_shoulder_right_camera"
    backend.evict_idle()
    assert teardowns == [True]
    assert backend.retained_case is None


def test_robolab_cross_task_worker_replacement_prevents_material_pool_mixing(
    monkeypatch,
) -> None:
    async def _run() -> None:
        mgr = SimPoolManager(
            environment="robolab",
            gpus=[0],
            num_workers=1,
            sim_python=sys.executable,
            sam3_endpoint=None,
            min_free_vram_gb=0.0,
            open_est_vram_gb=0.0,
        )
        events: list[str] = []
        old_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        fresh_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            old_worker = _WorkerHandle(
                worker_id=0,
                gpu=0,
                proc=old_proc,
                retained_case="robolab:TaskA:over_shoulder_left_camera",
            )
            mgr._workers.add(old_worker)
            mgr._idle.put_nowait(old_worker)

            orig_retire = mgr._retire_worker

            def _tracked_retire(handle: _WorkerHandle):
                events.append(f"retire:{handle.worker_id}")
                return orig_retire(handle)

            async def _fake_spawn(
                gpu: int | None, *, max_attempts: int = 3, enqueue_idle: bool = True
            ) -> _WorkerHandle:
                del max_attempts
                # Old subprocess must already be terminated before replacement spawns!
                assert old_proc.poll() is not None
                events.append(f"spawn:gpu={gpu}:enqueue={enqueue_idle}")
                w = _WorkerHandle(worker_id=1, gpu=gpu, proc=fresh_proc)
                mgr._workers.add(w)
                if enqueue_idle:
                    mgr._idle.put_nowait(w)
                return w

            async def _fake_rpc(self: _WorkerHandle, payload: dict[str, Any]) -> dict[str, Any]:
                events.append(f"rpc:{self.worker_id}:{payload['op']}")
                if payload["op"] == "open":
                    return {"initial_observation": "{}", "images": [], "image_cameras": []}
                if payload["op"] == "close":
                    return {
                        "closed": True,
                        "retained_case": "robolab:TaskB:over_shoulder_right_camera",
                    }
                return {}

            monkeypatch.setattr(mgr, "_retire_worker", _tracked_retire)
            monkeypatch.setattr(mgr, "_spawn_worker", _fake_spawn)
            monkeypatch.setattr(_WorkerHandle, "rpc", _fake_rpc)

            opened = await mgr.open_session(
                {
                    "task": {
                        "task_name": "TaskB",
                        "seed": 0,
                        "shoulder_camera": "over_shoulder_right_camera",
                    }
                }
            )
            sid = opened["session_id"]
            await mgr.close_session(sid)

            assert events == [
                "retire:0",
                "spawn:gpu=0:enqueue=False",
                "rpc:1:open",
                "rpc:1:close",
            ]
            # Subsequent same-task open reuses worker 1 warmly with zero retire/spawn!
            opened2 = await mgr.open_session(
                {
                    "task": {
                        "task_name": "TaskB",
                        "seed": 1,
                        "shoulder_camera": "over_shoulder_right_camera",
                    }
                }
            )
            await mgr.close_session(opened2["session_id"])
            assert events[-2:] == ["rpc:1:open", "rpc:1:close"]
        finally:
            for p in (old_proc, fresh_proc):
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=5)
            await mgr.shutdown()

    asyncio.run(_run())
    assert (
        _robolab_case_key({"task_name": "BananaInBowlTask", "seed": 3})
        == f"robolab:BananaInBowlTask:{resolve_robolab_shoulder_camera('BananaInBowlTask', 3)}"
    )


def test_robouniverse_fast_carb_proxy_locks_ao_dlssg_dlaa_and_preserves_translucency_and_nrd() -> None:
    assert "--/rtx/translucency/enabled=true" in RU_FAST_KIT_FLAGS
    assert "--/rtx/post/dlss/execMode=0" in RU_FAST_KIT_FLAGS
    assert not any("texturestreaming" in f.lower() for f in RU_FAST_KIT_FLAGS)
    assert "/rtx/translucency/enabled" not in _FAST_DISABLED_BOOL_SETTINGS
    assert "/rtx/reflections/enabled" not in _FAST_DISABLED_BOOL_SETTINGS

    store: dict[str, Any] = {}

    class RawSettings:
        def set_bool(self, k: str, v: bool) -> None:
            store[k] = bool(v)

        def set_int(self, k: str, v: int) -> None:
            store[k] = int(v)

        def set(self, k: str, v: Any) -> None:
            store[k] = v

        def get(self, k: str) -> Any:
            return store.get(k)

    proxy = _FastCarbSettingsProxy(RawSettings())

    # Simulate .zip sim_worker.py post-init & reset() writes:
    proxy.set_bool("/rtx/ambientOcclusion/enabled", True)
    proxy.set_bool("/rtx-transient/dlssg/enabled", True)
    proxy.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    proxy.set_int("/rtx/post/aa/op", 4)  # DLAA -> downgraded to DLSS Performance (3, execMode=0)
    proxy.set_int("/rtx/post/dlss/execMode", 2)
    # Metallic reflections, indirect diffuse, and glass translucency MUST stay intact!
    proxy.set_bool("/rtx/reflections/enabled", True)
    proxy.set_bool("/rtx/indirectDiffuse/enabled", True)
    proxy.set_bool("/rtx/translucency/enabled", True)
    proxy.set("/rtx/translucency/maxRefractionBounces", 4)

    assert store["/rtx/ambientOcclusion/enabled"] is False
    assert store["/rtx-transient/dlssg/enabled"] is False
    assert store["/rtx/pathtracing/optixDenoiser/enabled"] is False
    assert store["/rtx/post/aa/op"] == 3
    assert store["/rtx/post/dlss/execMode"] == 0
    assert store["/rtx/reflections/enabled"] is True
    assert store["/rtx/indirectDiffuse/enabled"] is True
    assert store["/rtx/translucency/enabled"] is True
    assert store["/rtx/translucency/maxRefractionBounces"] == 4


def test_robouniverse_sitecustomize_patches_viewport_aa_translucency_and_physx(
    tmp_path: Path,
) -> None:
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_CODE, encoding="utf-8")

    driver = tmp_path / "driver.py"
    driver.write_text(
        """
import json, sys, types

# Fake carb.settings
store = {}
class RawSettings:
    def set_bool(self, k, v): store[k] = bool(v)
    def set_int(self, k, v): store[k] = int(v)
    def set(self, k, v): store[k] = v
    def get(self, k): return store.get(k)

carb_mod = types.ModuleType("carb")
carb_settings_mod = types.ModuleType("carb.settings")
_raw = RawSettings()
carb_settings_mod.get_settings = lambda: _raw
carb_mod.settings = carb_settings_mod
sys.modules["carb"] = carb_mod
sys.modules["carb.settings"] = carb_settings_mod

# Fake omni.replicator.core
aa_calls = []
omni_mod = types.ModuleType("omni")
rep_pkg = types.ModuleType("omni.replicator")
rep_core = types.ModuleType("omni.replicator.core")
rep_core.create = types.SimpleNamespace(render_product=lambda *a, **kw: types.SimpleNamespace(path="/RP"))
rep_core.AnnotatorRegistry = types.SimpleNamespace(
    get_annotator=lambda name: types.SimpleNamespace(attach=lambda *a, **kw: None, get_data=lambda: None)
)
rep_core.orchestrator = types.SimpleNamespace(step=lambda *a, **kw: None)
rep_core.settings = types.SimpleNamespace(set_render_rtx_realtime=lambda antialiasing="FXAA": aa_calls.append(antialiasing))
sys.modules["omni"] = omni_mod
sys.modules["omni.replicator"] = rep_pkg
sys.modules["omni.replicator.core"] = rep_core

# Fake isaacsim.core.api.*
phys_records = {}
class PhysicsContext:
    def __init__(self, physics_dt=None, prim_path="/physicsScene", sim_params=None):
        if isinstance(sim_params, dict):
            for k, v in sim_params.items():
                phys_records[k] = v
    def __getattr__(self, name):
        if name.startswith("set_gpu_"):
            key = name[4:]
            return lambda val: phys_records.__setitem__(key, val)
        raise AttributeError(name)

class SimulationContext:
    def __init__(self, *a, **kw): pass

class World:
    def reset(self, *a, **kw): pass
    def step(self, *a, **kw): pass

for mname, attrs in [
    ("isaacsim.core", {}),
    ("isaacsim.core.api", {}),
    ("isaacsim.core.api.physics_context", {"PhysicsContext": PhysicsContext}),
    ("isaacsim.core.api.simulation_context", {"SimulationContext": SimulationContext}),
    ("isaacsim.core.api.world", {"World": World}),
]:
    m = types.ModuleType(mname)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[mname] = m

# Fake isaacsim module imported through _PostImportFinder
fake_isaac_pkg = sys.argv[1]
sys.path.insert(0, fake_isaac_pkg)
import isaacsim

app = isaacsim.SimulationApp({"headless": True, "width": 1280, "height": 720})
import carb.settings
s = carb.settings.get_settings()
s.set_bool("/rtx/ambientOcclusion/enabled", True)
s.set_bool("/rtx/reflections/enabled", True)
s.set_bool("/rtx/indirectDiffuse/enabled", True)
s.set_bool("/rtx/translucency/enabled", True)
rep_core.settings.set_render_rtx_realtime(antialiasing="DLAA")
PhysicsContext(sim_params={"gpu_max_num_partitions": 2})

print(json.dumps({
    "cfg": app.cfg,
    "store": store,
    "aa_calls": aa_calls,
    "phys_records": phys_records,
}))
""",
        encoding="utf-8",
    )

    isaac_pkg_parent = tmp_path / "fake_pkgs"
    isaac_pkg_parent.mkdir()
    (isaac_pkg_parent / "isaacsim.py").write_text(
        "class SimulationApp:\n"
        "    def __init__(self, launch_config=None, experience='', *a, **kw):\n"
        "        self.cfg = launch_config\n",
        encoding="utf-8",
    )

    repo_root = str(Path(__file__).resolve().parents[4])
    env = {
        **os.environ,
        "PYTHONPATH": f"{site_dir}:{repo_root}",
        "RPENT_RENDER_QUALITY": "fast",
        "RPENT_PHYSICAL_GPU": "3",
    }
    out = subprocess.check_output(
        [sys.executable, str(driver), str(isaac_pkg_parent)],
        env=env,
        text=True,
        timeout=20.0,
    )
    payload = json.loads(out.strip().splitlines()[-1])
    cfg = payload["cfg"]
    assert cfg["width"] == 64
    assert cfg["height"] == 64
    assert cfg["window_width"] == 64
    assert cfg["window_height"] == 64
    assert cfg["anti_aliasing"] == 3
    assert cfg["denoiser"] is False
    assert cfg["disable_viewport_updates"] is True
    assert cfg["active_gpu"] == 3
    assert "--/rtx/translucency/enabled=true" in cfg["extra_args"]
    assert "--/rtx/post/dlss/execMode=0" in cfg["extra_args"]
    assert not any("texturestreaming" in str(f).lower() for f in cfg["extra_args"])

    assert payload["aa_calls"] == ["DLSS"]
    assert payload["store"]["/rtx/ambientOcclusion/enabled"] is False
    assert payload["store"]["/rtx/pathtracing/optixDenoiser/enabled"] is False
    assert payload["store"]["/rtx/reflections/enabled"] is True
    assert payload["store"]["/rtx/indirectDiffuse/enabled"] is True
    assert payload["store"]["/rtx/translucency/enabled"] is True

    # Explicit sim_params override is respected; all unset capacities get single-scene defaults!
    assert payload["phys_records"]["gpu_max_num_partitions"] == 2
    for key, expected in _SINGLE_SCENE_PHYSX_GPU_CAPACITIES.items():
        if key != "gpu_max_num_partitions":
            assert payload["phys_records"][key] == expected


def test_prepare_isaac_worker_cache_heals_dangling_texturecache_and_stage_shm_rewrites_editable_finder(
    tmp_path: Path,
) -> None:
    tpl = tmp_path / "tpl"
    ov_dir = tpl / "xdg_cache" / "ov"
    ov_dir.mkdir(parents=True)
    missing_target = tmp_path / "fresh_container_cache" / "ov" / "texturecache"
    (ov_dir / "texturecache").symlink_to(missing_target)

    wdir = tmp_path / "worker-0"
    prepare_isaac_worker_cache(tpl, wdir)
    healed = wdir / "xdg_cache" / "ov" / "texturecache"
    assert healed.is_dir()

    # Also verify PEP 660 *editable*.py finder rewriting in stage_shm.py.
    venv_dir = tmp_path / "staged" / "envs" / "robolab"
    sp = venv_dir / "lib" / "python3.11" / "site-packages"
    sp.mkdir(parents=True)
    finder = sp / "__editable___rpent_0_1_0_finder.py"
    finder.write_text(
        "MAPPING = {'robots': '/mnt/public/xzxuan/repos/RPent/robots', "
        "'rpent': '/mnt/public/xzxuan/repos/RPent/rpent'}\n",
        encoding="utf-8",
    )
    rewritten = rewrite_staged_venv(
        venv_dir,
        stage_root=tmp_path / "staged",
        staged_rpent=tmp_path / "staged" / "repos" / "RPent",
        old_roots=["/mnt/public/xzxuan"],
    )
    assert str(finder) in rewritten
    updated = finder.read_text(encoding="utf-8")
    assert "/mnt/public" not in updated
    assert str(tmp_path / "staged" / "repos" / "RPent" / "robots") in updated


def test_robolab_reset_scene_restores_articulation_targets_ik_controller_and_predicate_state(
    monkeypatch,
) -> None:
    class _FakeTensor:
        def __init__(self, vals: list[float]) -> None:
            self.vals = list(vals)

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self.vals)

        def zero_(self) -> _FakeTensor:
            self.vals = [0.0 for _ in self.vals]
            return self

    pos_targets: list[list[float]] = []
    vel_targets: list[list[float]] = []
    eff_targets: list[list[float]] = []
    ik_resets: list[bool] = []
    proc_act = _FakeTensor([1.5, -2.0])
    fake_art = SimpleNamespace(
        data=SimpleNamespace(
            default_joint_pos=_FakeTensor([0.1, 0.2, 0.3]),
            default_joint_vel=_FakeTensor([0.0, 0.0, 0.0]),
        ),
        set_joint_position_target=lambda t: pos_targets.append(list(t.vals)),
        set_joint_velocity_target=lambda t: vel_targets.append(list(t.vals)),
        set_joint_effort_target=lambda t: eff_targets.append(list(t.vals)),
    )
    fake_ws_mod = SimpleNamespace(
        _global_world=SimpleNamespace(_predicate_state={"latched_goal": {"done": True}})
    )
    monkeypatch.setitem(
        sys.modules, "robolab.core.world.world_state", fake_ws_mod
    )

    rt = RoboLabEpisodeRuntime.__new__(RoboLabEpisodeRuntime)
    rt._defer_render = False
    rt._render_dirty = False
    rt._slot_diverged = set()
    rt._slot_last_action = {}
    rt._scene = SimpleNamespace(
        scene=SimpleNamespace(articulations={"robot": fake_art}),
        reset_eval_state=lambda: None,
        reset=lambda seed=None: None,
        action_manager=SimpleNamespace(
            get_term=lambda name: SimpleNamespace(
                cfg=SimpleNamespace(
                    controller=SimpleNamespace(ik_params={"lambda_val": 0.05})
                ),
                _ik_controller=SimpleNamespace(reset=lambda: ik_resets.append(True)),
                _processed_actions=proc_act,
            )
        ),
        recorder_manager=None,
    )

    rt._reset_scene(7)

    assert pos_targets == [[0.1, 0.2, 0.3]]
    assert vel_targets == [[0.0, 0.0, 0.0]]
    assert eff_targets == [[0.0, 0.0, 0.0]]
    assert ik_resets == [True]
    assert proc_act.vals == [0.0, 0.0]
    assert fake_ws_mod._global_world._predicate_state == {}


def test_robolab_cross_task_failed_spawn_releases_vram_and_enforces_max_workers_per_case(
    monkeypatch,
) -> None:
    async def _run_failed_spawn_releases_vram() -> None:
        free = {0: 16384.0}
        mgr = SimPoolManager(
            environment="robolab",
            gpus=[0],
            num_workers=1,
            sim_python=sys.executable,
            sam3_endpoint=None,
            min_free_vram_gb=4.5,
            open_est_vram_gb=3.5,
            open_oom_retries=0,
            vram_provider=lambda: free.copy(),
        )
        assert mgr.max_workers_per_case == 4
        old_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        bg_spawns: list[bool] = []
        try:
            old_w = _WorkerHandle(
                worker_id=0,
                gpu=0,
                proc=old_proc,
                retained_case="robolab:TaskA:over_shoulder_left_camera",
            )
            mgr._workers.add(old_w)
            mgr._idle.put_nowait(old_w)

            async def _failing_spawn(
                gpu: int | None, *, max_attempts: int = 3, enqueue_idle: bool = True
            ) -> _WorkerHandle:
                del gpu, max_attempts
                if not enqueue_idle:
                    raise RuntimeError("synthetic Kit boot failure")
                bg_spawns.append(True)
                w = _WorkerHandle(
                    worker_id=99, gpu=0, proc=SimpleNamespace(poll=lambda: None)
                )
                mgr._workers.add(w)
                mgr._idle.put_nowait(w)
                return w

            monkeypatch.setattr(mgr, "_spawn_worker", _failing_spawn)

            with pytest.raises(RuntimeError, match="synthetic Kit boot failure"):
                await mgr.open_session(
                    {"task": {"task_name": "TaskB", "seed": 0}}
                )
            await asyncio.sleep(0.05)
            # No AttributeError on worker.gpu and zero leaked pending VRAM!
            assert mgr._pending_open_vram_mb == {}
            assert mgr._active_case_count("robolab:TaskB:over_shoulder_left_camera") == 0
            assert bg_spawns == [True]
        finally:
            if old_proc.poll() is None:
                old_proc.kill()
                old_proc.wait(timeout=5)
            await mgr.shutdown()

    async def _run_max_workers_per_case_cap_during_cross_task_respawn() -> None:
        mgr = SimPoolManager(
            environment="robolab",
            gpus=[0],
            num_workers=4,
            sim_python=sys.executable,
            sam3_endpoint=None,
            max_workers_per_case=2,
            min_free_vram_gb=0.0,
            open_est_vram_gb=0.0,
        )
        procs = [
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            for _ in range(8)
        ]
        retired_ids: list[int] = []
        next_fresh_idx = 4
        try:
            for i in range(4):
                w = _WorkerHandle(
                    worker_id=i,
                    gpu=0,
                    proc=procs[i],
                    retained_case=f"robolab:WarmTask{i}:over_shoulder_left_camera",
                )
                mgr._workers.add(w)
                mgr._idle.put_nowait(w)

            orig_retire = mgr._retire_worker

            def _track_retire(handle: _WorkerHandle):
                retired_ids.append(handle.worker_id)
                return orig_retire(handle)

            async def _slow_spawn(
                gpu: int | None, *, max_attempts: int = 3, enqueue_idle: bool = True
            ) -> _WorkerHandle:
                nonlocal next_fresh_idx
                del max_attempts
                await asyncio.sleep(0.15)
                idx = next_fresh_idx
                next_fresh_idx += 1
                w = _WorkerHandle(worker_id=idx, gpu=gpu, proc=procs[idx])
                mgr._workers.add(w)
                if enqueue_idle:
                    mgr._idle.put_nowait(w)
                return w

            async def _fake_rpc(
                self: _WorkerHandle, payload: dict[str, Any]
            ) -> dict[str, Any]:
                if payload["op"] == "open":
                    await asyncio.sleep(0.05)
                    return {"initial_observation": "{}", "images": [], "image_cameras": []}
                if payload["op"] == "close":
                    return {
                        "closed": True,
                        "retained_case": "robolab:NewTask:over_shoulder_left_camera",
                    }
                return {}

            monkeypatch.setattr(mgr, "_retire_worker", _track_retire)
            monkeypatch.setattr(mgr, "_spawn_worker", _slow_spawn)
            monkeypatch.setattr(_WorkerHandle, "rpc", _fake_rpc)

            async def _one_traj(seed: int) -> None:
                res = await mgr.open_session(
                    {"task": {"task_name": "NewTask", "seed": seed}}
                )
                await asyncio.sleep(0.05)
                await mgr.close_session(res["session_id"])

            # 4 concurrent trajectories for NewTask on a 4-worker pool with max_workers_per_case=2:
            # strictly 2 old workers may be retired & respawned; the other 2 warm workers MUST stay untouched!
            await asyncio.gather(*(_one_traj(s) for s in range(4)))
            assert len(retired_ids) == 2
            preserved = [
                w.retained_case
                for w in mgr._workers
                if w.retained_case and "WarmTask" in w.retained_case
            ]
            assert len(preserved) == 2
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=5)
            await mgr.shutdown()

    asyncio.run(_run_failed_spawn_releases_vram())
    asyncio.run(_run_max_workers_per_case_cap_during_cross_task_respawn())


def test_sim_pool_router_sticky_affinity_for_single_slot_robolab_and_per_case_cap_503() -> None:
    router = SimPoolRouter(
        environment="robolab",
        backends=["http://node-1:28564", "http://node-2:28564", "http://node-3:28564"],
    )
    router._capacity = dict.fromkeys(router.backends, 64)
    # Even with _cohort_backends empty (slots_per_worker == 1), same RoboLab task sticks to one node,
    # and implicit vs explicit over_shoulder_left_camera hash identically!
    assert not router._cohort_backends
    b_implicit = router._pick_backend(
        payload={"task": {"task_name": "BananaInBowlTask", "seed": 0}}
    )
    b_explicit = router._pick_backend(
        payload={
            "task": {
                "task_name": "BananaInBowlTask",
                "seed": 5,
                "shoulder_camera": "over_shoulder_left_camera",
            }
        }
    )
    assert b_implicit == b_explicit
    assert _is_cohort_busy_503(
        503,
        "SimPoolManager(robolab) per-case cap busy: 'robolab:BananaInBowlTask:over_shoulder_left_camera'",
    )


def test_robouniverse_shm_scratch_scoped_under_worker_isaac_cache_dir(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "isaac_caches"
    cache_root.mkdir()
    resolved = _resolve_robouniverse_scratch_dir(
        Path("/tmp/rpent-robouniverse-pool-abc123/worker-7"),
        str(cache_root),
    )
    assert resolved == (
        cache_root / "workers" / "rpent-robouniverse-pool-abc123" / "worker-7" / "ru_scratch"
    )
    # Simulate an orphaned session scratch inside worker-7 and confirm _cleanup_worker_process reaps it!
    orphan_session = resolved / "rpent-robouniverse-deadbeef"
    orphan_session.mkdir(parents=True)
    (orphan_session / "_cached_scene_1.usda").write_text("usda", encoding="utf-8")

    mgr = SimPoolManager(
        environment="robouniverse",
        gpus=[],
        num_workers=1,
        sim_python=sys.executable,
        sam3_endpoint=None,
    )
    handle = _WorkerHandle(
        worker_id=7,
        gpu=0,
        proc=None,
        isaac_cache_dir=cache_root / "workers" / "rpent-robouniverse-pool-abc123" / "worker-7",
    )
    mgr._cleanup_worker_process(handle)
    assert not orphan_session.exists()
    assert not handle.isaac_cache_dir.exists()
    asyncio.run(mgr.shutdown())
