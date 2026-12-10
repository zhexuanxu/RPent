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

"""Unit tests for RPent 6-Feature Pack (Features 1, 2, 3, 4)."""

from __future__ import annotations

import inspect
import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

RPENT_ROOT = Path(__file__).resolve().parents[4]


# ---------------------------------------------------------------------------
# Feature 1: Shared Per-GPU CuRobo RPC Service & Client
# ---------------------------------------------------------------------------


def test_curobo_client_and_server_world_hash_and_lock():
    from robots.robotwin.curobo_client import RemoteCuroboPlanner
    from robots.robotwin.curobo_server import CuroboFacade

    world_updates: list[dict] = []
    in_flight = 0
    max_concurrent = 0

    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self._arr = np.asarray(arr, dtype=np.float64)

        def to(self, _dev: str):
            return self._arr

        def item(self):
            return self._arr.item()

    class _FakeMotionGen:
        def __init__(self, **_kwargs):
            self.resets = 0

        def update_world(self, world):
            world_updates.append({"world": world})

        def reset(self, reset_seed: bool = True):
            self.resets += 1

        def plan_single(self, joint_angles, goal_pose_list, constraint_pose=None):
            nonlocal in_flight, max_concurrent
            in_flight += 1
            max_concurrent = max(max_concurrent, in_flight)
            time.sleep(0.02)
            in_flight -= 1
            pos = np.asarray([joint_angles, joint_angles], dtype=np.float64)
            vel = np.zeros_like(pos)
            return SimpleNamespace(
                success=_FakeTensor(np.array(True)),
                interpolated_plan=SimpleNamespace(
                    position=_FakeTensor(pos),
                    velocity=_FakeTensor(vel),
                ),
            )

    facade = CuroboFacade(cuda_device=0, planner_factory=_FakeMotionGen)
    assert facade.health()["ok"] is True

    class _LocalRPC:
        def call(self, method: str, kwargs=None, timeout_s=None):
            del timeout_s
            return facade._rpc[method](**(kwargs or {}))

    pose_origin = SimpleNamespace(p=np.array([0.0, 0.0, 0.0]), q=np.array([1.0, 0.0, 0.0, 0.0]))
    pose_target = SimpleNamespace(p=np.array([0.3, 0.1, 0.4]), q=np.array([1.0, 0.0, 0.0, 0.0]))
    robot_cfg = {"planner": {"frame_bias": [0.0, 0.0, 0.0]}, "kinematics": {"urdf": "aloha.urdf"}}

    p1 = RemoteCuroboPlanner(
        robot_origion_pose=pose_origin,
        active_joints_name=["j0", "j1"],
        all_joints=["j0", "j1"],
        robot_config=robot_cfg,
        client=_LocalRPC(),
    )
    p2 = RemoteCuroboPlanner(
        robot_origion_pose=pose_origin,
        active_joints_name=["j0", "j1"],
        all_joints=["j0", "j1"],
        robot_config=robot_cfg,
        client=_LocalRPC(),
    )

    # Concurrent calls must serialize cleanly via server lock (max_concurrent == 1)
    outs = []
    threads = [
        threading.Thread(
            target=lambda p=pl: outs.append(p.plan_path([0.1, 0.2], pose_target, arms_tag="left"))
        )
        for pl in (p1, p2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(outs) == 2
    assert max_concurrent == 1
    assert np.array_equal(outs[0]["position"], outs[1]["position"])
    assert outs[0]["status"] == "Success"
    # Same world config -> 0 redundant update_world calls, 1 cached MotionGen shared by both planners
    assert len(world_updates) == 0
    assert facade.stats()["cached_planners"] == 1
    assert facade.stats()["cache_misses"] == 1

    # Changing world triggers exactly 1 update_world, then subsequent identical world hits cache
    p1._world_config["cuboid"]["extra"] = {"dims": [0.1, 0.1, 0.1], "pose": [0, 0, 0, 1, 0, 0, 0]}
    p1._world_hash = "changed_hash"
    p1.plan_path([0.1, 0.2], pose_target)
    assert len(world_updates) == 1
    p1.plan_path([0.1, 0.2], pose_target)
    assert len(world_updates) == 1

    # Gripper linear interpolation runs locally
    g = p1.plan_grippers(0.0, 1.0)
    assert g["num_step"] == 200 and g["result"][-1] == pytest.approx(1.0)


def test_sim_service_yaml_templates_valid_and_no_private_ips():
    private_url_re = re.compile(
        r"http://(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d+\.\d+"
    )
    private_host_re = re.compile(r"(?:henv_|xzxuan)", re.IGNORECASE)
    for rel in (
        "tools/rl/sim_services_6env_h100.example.yaml",
        "tools/rl/sim_services_stage1_4env_h100.example.yaml",
        "tools/rl/sim_services_6env_5node_h100.example.yaml",
        "tools/rl/sim_services_pear80_stage1_5env_h100.example.yaml",
        "tools/rl/sim_services_pear80_stage2_7env_h100.example.yaml",
        "tools/rl/sim_services_pear80_stage3_7env_sim2real_h100.example.yaml",
    ):
        text = (RPENT_ROOT / rel).read_text()
        assert not private_url_re.search(text), rel
        assert not private_host_re.search(text), rel
        assert "/mnt/public/" not in text and "/dev/shm/" not in text, rel
        cfg = yaml.safe_load(text)
        assert "sam3" in cfg and "simulators" in cfg
        if "robotwin" in cfg["simulators"]:
            assert "curobo" in cfg
            assert cfg["curobo"]["backend_base_port"] == 28530

    s1 = yaml.safe_load(
        (RPENT_ROOT / "tools/rl/sim_services_pear80_stage1_5env_h100.example.yaml").read_text()
    )
    assert sum(int(v["workers"]) for v in s1["simulators"].values()) == 556
    assert set(s1["simulators"]) == {"robolab", "robopaint", "maniskill", "libero", "metaworld"}

    s2 = yaml.safe_load(
        (RPENT_ROOT / "tools/rl/sim_services_pear80_stage2_7env_h100.example.yaml").read_text()
    )
    assert sum(int(v["workers"]) for v in s2["simulators"].values()) == 444
    assert len(s2["simulators"]) == 7

    s3 = yaml.safe_load(
        (
            RPENT_ROOT / "tools/rl/sim_services_pear80_stage3_7env_sim2real_h100.example.yaml"
        ).read_text()
    )
    assert sum(int(v["workers"]) for v in s3["simulators"].values()) == 444
    assert s3["env"]["RPENT_SIM2REAL_CONFIG"] == "stage3"
    assert s3["simulators"]["robolab"]["env"]["RPENT_ROBOLAB_RANDOMIZE_SHOULDER"] == "1"
    assert s3["simulators"]["robopaint"]["env"]["RPENT_SIM2REAL_CONFIG"] == ""

    router_rel = "tools/rl/sim_routers_pear80_7env.example.yaml"
    router_text = (RPENT_ROOT / router_rel).read_text()
    assert not private_url_re.search(router_text)
    assert not private_host_re.search(router_text)
    assert "/mnt/public/" not in router_text and "/dev/shm/" not in router_text
    router_cfg = yaml.safe_load(router_text)
    assert len(router_cfg["routers"]) == 7
    assert {int(v["port"]) for v in router_cfg["routers"].values()} == set(range(28561, 28568))
    for r in router_cfg["routers"].values():
        assert len(r["backends"]) == 2


# ---------------------------------------------------------------------------
# Feature 2 & 3: RoboDojo 54-Task Anti-Leak Instructions & Cohort-8 Isolation
# ---------------------------------------------------------------------------


def test_robodojo_all_54_instructions_anti_leak_and_typo_fix():
    from robots.robodojo.task_instructions import (
        ROBODOJO_COMPLETION_CRITERIA,
        enrich_robodojo_instruction,
    )

    assert len(ROBODOJO_COMPLETION_CRITERIA) == 54
    # Strictly forbid numeric thresholds, units, coordinates, or internal symbol names
    leak_pattern = re.compile(
        r"(\b0\.\d+\b|\b\d+\s*(cm|mm|m|deg|rad|pixels?)\b|reward_manager|func_parser|"
        r"get_score|qpos|env_idx|slot_id|subtask_state)",
        re.IGNORECASE,
    )
    for task_name, criteria in ROBODOJO_COMPLETION_CRITERIA.items():
        assert isinstance(criteria, str) and len(criteria.strip()) >= 20, task_name
        assert not leak_pattern.search(criteria), f"Potential leak in {task_name}: {criteria}"

    enriched = enrich_robodojo_instruction(
        "pick blocks in order ofblue then red", "stack_blocks_by_language"
    )
    assert "order of blue" in enriched
    assert "order ofblue" not in enriched
    assert "Completion criteria:" in enriched


def test_robodojo_cohort8_reward_manager_isolation_and_score_normalization():
    from robots.robodojo.rlinf_env import (
        _read_robodojo_progress_score,
        _restore_reward_manager_slots,
        _snapshot_reward_manager_slots,
    )

    def fn(x):
        return x + 1
    fp = SimpleNamespace(
        pre_state=[{"s": 0}, {"s": 0}],
        robot_origin_endpose=[np.zeros(7), np.zeros(7)],
        joint_ratio_transition_state=[{"t": 0, "cb": fn}, {"t": 0, "cb": fn}],
    )
    rm = SimpleNamespace(
        score_list=[[0.0], [0.0]],
        score_achieved=[[False], [False]],
        score_completed_count=[0, 0],
        score_meta=[{"k": 0}, {"k": 0}],
        score_trigger_meta=[{}, {}],
        final_score_list=[[0.0], [0.0]],
        final_score_achieved=[[False], [False]],
        final_score_completed_count=[0, 0],
        final_score_meta=[{}, {}],
        _gated_score_lst=[[{"score": 0, "fn": fn}], [{"score": 0, "fn": fn}]],
        func_parser=fp,
    )
    env = SimpleNamespace(reward_manager=rm)
    snap0 = _snapshot_reward_manager_slots(env, [0])

    # Mutate both slot 0 and slot 1 independently
    rm.score_completed_count[0] = 3
    rm.score_achieved[0][0] = True
    rm.score_meta[0]["k"] = 9
    fp.pre_state[0]["s"] = 5
    rm.score_completed_count[1] = 2
    fp.pre_state[1]["s"] = 4

    # Restore ONLY slot 0 -> slot 0 resets cleanly, slot 1 preserved, callable preserved!
    _restore_reward_manager_slots(env, snap0)
    assert rm.score_completed_count[0] == 0
    assert rm.score_achieved[0][0] is False
    assert rm.score_meta[0]["k"] == 0
    assert fp.pre_state[0]["s"] == 0
    assert fp.joint_ratio_transition_state[0]["cb"] is fn
    assert rm.score_completed_count[1] == 2
    assert fp.pre_state[1]["s"] == 4

    # Score normalization: 0..100 -> [0, 1], unimplemented -> 0.0
    env_scored = SimpleNamespace(
        get_score=lambda: None,
        reward_manager=SimpleNamespace(get_score=lambda: np.array([65.0, 120.0])),
    )
    assert _read_robodojo_progress_score(env_scored, 0) == pytest.approx(0.65)
    assert _read_robodojo_progress_score(env_scored, 1) == pytest.approx(1.0)

    def _raise_not_impl():
        raise NotImplementedError

    env_unimpl = SimpleNamespace(
        get_score=_raise_not_impl,
        reward_manager=SimpleNamespace(get_score=_raise_not_impl),
    )
    assert _read_robodojo_progress_score(env_unimpl, 0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Feature 2 & 3: RoboLab 120 Specific Instructions & SubtaskStateMachine Reset
# ---------------------------------------------------------------------------


def test_robolab_catalog_120_specific_and_subtask_reset():
    from robots.robolab.episode_server import (
        _read_subtask_score,
        _reset_subtask_tracker,
    )

    catalog = json.loads(
        (RPENT_ROOT / "robots/robolab/task_catalog.json").read_text()
    )
    assert catalog.get("instruction_tier") == "specific"
    tasks = catalog["tasks"]
    assert len(tasks) == 120
    for name, entry in tasks.items():
        assert entry.get("instruction"), name
        assert entry.get("instruction_default"), name

    # Verify _read_subtask_score & _reset_subtask_tracker on wrapped IsaacLab recorder term
    called_reset = []
    sm0 = SimpleNamespace(get_total_score=lambda: 0.75, subtasks=["s1", "s2"])
    sm1 = SimpleNamespace(get_total_score=lambda: 0.5, subtasks=["s1", "s2"])
    term = SimpleNamespace(
        subtask_state_machines=[sm0, sm1],
        reset=lambda env_ids=None: called_reset.append(list(env_ids)),
        infos=[{"score": 0.75}, {"score": 0.5}],
        _final_infos=[{"score": 0.75}, {"score": 0.5}],
        _last_error_infos=[{"err": 1}, {"err": 2}],
        _last_error_scores=[0.75, 0.5],
    )
    fake_env = SimpleNamespace(
        recorder_manager=SimpleNamespace(_terms={"record_subtask_completion": term})
    )
    assert _read_subtask_score(fake_env, 0) == pytest.approx(0.75)
    _reset_subtask_tracker(fake_env, [0])
    assert called_reset == [[0]]
    assert term.infos[0]["score"] == 0.0 and term.infos[0]["total"] == 2
    assert term.infos[1] == {"score": 0.5}
    assert term._final_infos[0] is None and term._final_infos[1] == {"score": 0.5}
    assert term._last_error_infos[0] is None and term._last_error_infos[1] == {"err": 2}
    assert term._last_error_scores[0] == 0.0 and term._last_error_scores[1] == 0.5


# ---------------------------------------------------------------------------
# Feature 3: RoboTwin full_description Sanitization & Dynamic Instantiation
# ---------------------------------------------------------------------------


def test_robotwin_full_description_sanitization_and_dynamic_instantiation():
    from robots.robotwin.instructions import (
        resolve_robotwin_full_description,
        sanitize_full_description,
    )

    dirty = "Place <the geen block> on <the red mat> (THIS MUST BE REFERRED TO) using BOTH!!! arms simultaneously!!!"
    clean = sanitize_full_description(dirty)
    assert "<" not in clean and ">" not in clean
    assert "THIS MUST BE REFERRED TO" not in clean
    assert "green block" in clean
    assert "BOTH!!!" not in clean and "simultaneously!!!" not in clean

    # Dynamic instantiation for place_a2b_left ({A} & {B})
    resolved = resolve_robotwin_full_description(
        "place_a2b_left",
        task_info={"info": {"{A}": "blue mug", "{B}": "wooden coaster"}},
        raw_full_description="Put <object A> to the left of <object B>.",
    )
    assert "blue mug" in resolved and "wooden coaster" in resolved
    assert "<" not in resolved

    # Dynamic placeholder {a} expansion in put_object_cabinet
    resolved_cab = resolve_robotwin_full_description(
        "put_object_cabinet",
        task_info={"info": {"{A}": "red apple", "{a}": "left"}},
        raw_full_description="Use {a} to open the cabinet and place the target inside.",
    )
    assert "{a}" not in resolved_cab and "left arm" in resolved_cab and "red apple" in resolved_cab


# ---------------------------------------------------------------------------
# Feature 3: Scipy Verification of All 6 orientation_rpy Rows & Strict Gating
# ---------------------------------------------------------------------------


def test_orientation_rpy_cheatsheet_scipy_math_and_env_gating():
    from scipy.spatial.transform import Rotation

    from robots.rl.toolkit import render_prompts

    pi = np.pi
    expected = [
        ([pi, 0.0, 0.0], [0.0, 0.0, -1.0]),                                  # straight down (-Z)
        ([pi, -pi / 4, 0.0], [np.sin(pi / 4), 0.0, -np.cos(pi / 4)]),        # 45 deg forward (+X, -Z)
        ([pi, -pi / 2, 0.0], [1.0, 0.0, 0.0]),                               # horizontal forward (+X)
        ([pi, pi / 2, 0.0], [-1.0, 0.0, 0.0]),                               # horizontal backward (-X)
        ([-pi / 2, 0.0, 0.0], [0.0, 1.0, 0.0]),                              # horizontal left (+Y)
        ([pi / 2, 0.0, 0.0], [0.0, -1.0, 0.0]),                              # horizontal right (-Y)
    ]
    for rpy, want_dir in expected:
        got_dir = Rotation.from_euler("xyz", rpy).apply([0.0, 0.0, 1.0])
        assert np.allclose(got_dir, want_dir, atol=1e-6), f"rpy={rpy}: got {got_dir}, want {want_dir}"

    # Verify the fixed-axis yaw trap example: [pi, -pi/4, pi/2] points (+Y, -Z), NOT (+X, -Z)!
    trap_dir = Rotation.from_euler("xyz", [pi, -pi / 4, pi / 2]).apply([0.0, 0.0, 1.0])
    assert np.allclose(trap_dir, [0.0, np.sin(pi / 4), -np.cos(pi / 4)], atol=1e-6)

    # Included for 6-DoF gripper envs (libero, robotwin, robodojo, robolab, maniskill w/ gripper)
    for env_name in ("libero", "robotwin", "robodojo", "robolab", "maniskill"):
        sys_p, _ = render_prompts(
            environment=env_name,
            include_orientation_cheatsheet=True,
        )
        assert "orientation_rpy" in sys_p
        assert "-1.57" in sys_p
        assert "Keep thinking concise and act-then-observe." in sys_p

    # Strictly EXCLUDED for MetaWorld (position_only) and ManiSkill panda_stick (has_gripper=False)
    mw_sys, _ = render_prompts(environment="metaworld")
    assert "-1.57" not in mw_sys
    assert "Keep thinking concise and act-then-observe." in mw_sys

    stick_sys, _ = render_prompts(
        environment="maniskill",
        include_orientation_cheatsheet=False,
    )
    assert "-1.57" not in stick_sys
    assert "Keep thinking concise and act-then-observe." in stick_sys


# ---------------------------------------------------------------------------
# Feature 4: max_actions_per_call == 4 & default_max_turns (60 RoboDojo / 40)
# ---------------------------------------------------------------------------


def test_feature4_action_limit_and_default_max_turns():
    from robots.rl.envs import DEFAULT_MAX_TURNS, default_max_turns
    from robots.rl.pool.http_app import OpenRequest
    from robots.rl.protocol.sim_client import SimPoolClient
    from robots.rl.toolkit import RLToolkit, episode_tools, openai_tool_schemas

    assert DEFAULT_MAX_TURNS["robodojo"] == 60
    assert DEFAULT_MAX_TURNS["libero"] == 40
    assert default_max_turns("robodojo") == 60
    for env_name in ("libero", "robotwin", "robolab", "metaworld", "maniskill"):
        assert default_max_turns(env_name) == 40

    assert inspect.signature(RLToolkit.__init__).parameters["max_actions_per_call"].default == 4
    assert inspect.signature(episode_tools).parameters["max_actions"].default == 4
    assert inspect.signature(SimPoolClient.open_session).parameters["max_actions_per_call"].default == 4
    assert OpenRequest.model_fields["max_actions_per_call"].default == 4

    schemas = openai_tool_schemas(episode_tools(None, environment="libero"))
    act_schema = next(s for s in schemas if s["function"]["name"] == "execute_actions")
    assert act_schema["function"]["parameters"]["properties"]["actions"]["maxItems"] == 4
