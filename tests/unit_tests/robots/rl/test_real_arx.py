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

"""Physical ARX5 Harness contracts against two loopback RPC services."""

import json
import sys
import zlib
from contextlib import ExitStack, closing
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robots.arx5.cameras import capture_observation
from robots.arx5.env_server import Arx5StatusFacade
from robots.arx5.motion import Arx5Motion
from robots.rl.envs.real_arx_rpc import ArxStation
from robots.rl.toolkit import RLToolkit
from rpent.utils.rpc.http_rpc import HttpRpcServer
from tools.rl import run_real_arx, run_real_franka


@pytest.fixture
def station(tmp_path):
    calls = []
    arms = {}
    poses = {}
    views = {}

    def pixels(shape, dtype):
        return np.frombuffer(zlib.compress(np.ones(shape, dtype).tobytes()), np.uint8)

    cameras = {}
    for name in ("head", "left_wrist", "right_wrist"):
        cameras[name] = {
            "serial": name,
            "size": [64, 48],
            "parent_from_camera": np.eye(4).tolist(),
        }
        views[name] = {
            "serial": name,
            "intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24},
            "rgb_zlib": pixels((48, 64, 3), "u1"),
            "depth_m_zlib": pixels((48, 64), "<f4"),
        }

    def dispatch(side, method, args, kwargs):
        if method == "env.get_observation":
            assert side == "right"
            return {"observation_id": "test", "poses": poses, "views": views}
        if method == "env.observe":
            return poses[side]
        if method == "env.preview_interpolated_pose":
            assert kwargs["token"] == side
            return {"status": "prepared"}
        calls.append((side, method, kwargs))
        assert kwargs["token"] == side
        return {
            "ok": True,
            "command_sent": True,
            "control": {"ready": True, "token": side},
            "status": "completed",
        }

    ports = {"left": "can1", "right": "can3"}
    with ExitStack() as stack:
        for side, port in ports.items():
            server = stack.enter_context(
                HttpRpcServer(
                    ("127.0.0.1", 0), lambda *args, s=side: dispatch(s, *args)
                )
            )
            Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
            stack.callback(server.shutdown)
            base = np.eye(4)
            base[:3, 3] = [0, 0.3 if side == "left" else -0.3, 0.18]
            arms[side] = {
                "endpoint": f"http://127.0.0.1:{server.server_port}",
                "table_from_base": base.tolist(),
            }
            poses[side] = {
                "schema": "rpent.arx5.status.v1",
                "arm": side,
                "arm_type": 0,
                "can_port": port,
                "tcp_frame": f"{side}_sdk_zero",
                "gripper_open_rad": 5,
                "gripper_closed_rad": 0,
                "control": {"ready": True, "token": side},
                "state": {
                    "tcp_xyz_m": [0.2, 0, 0.1],
                    "tcp_quaternion_xyzw": [0, 0, 0, 1],
                    "gripper_position_rad": 2.5,
                },
            }
        config = tmp_path / "eval.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "station": "station.yaml",
                    "can_ports": ports,
                    "jaw_axis_j6": [0, 1, 0],
                }
            )
        )
        (tmp_path / "station.yaml").write_text(
            yaml.safe_dump(
                {"arms": arms, "cameras": cameras, "j6_to_tcp_m": [0.12, 0, 0]}
            )
        )
        yield config, calls, views, poses


@pytest.mark.parametrize("arm", ["left", "right", "dual"])
def test_actions_and_frames(station, arm):
    config, calls, _, _ = station
    with closing(ArxStation(config, arm, "test", allow_motion=True)) as env:
        dual = arm == "dual"
        with closing(
            RLToolkit(
                environment="real_dual_arx" if dual else "real_arx",
                runtime_kwargs={"env": env},
            )
        ) as tk:
            obs = tk.initial_observation()
            assert len(obs.images) == (3 if dual else 2)
            state = obs.data["state"]
            if dual:
                state = state["left"]
            np.testing.assert_allclose(
                state["pose"]["xyz"], [32, 30 if dual else 0, 10]
            )
            assert state["opening"] == 0.5
            target = {"arm": "left"} if dual else {}
            tk.execute_tool(
                "execute_actions",
                {
                    "actions": [
                        {
                            "action": "move_to",
                            "xyz": [35, 30 if dual else 0, 10],
                            **target,
                        },
                        {"action": "set_gripper", "opening": 0, **target},
                    ]
                },
            )
            assert [c[0] for c in calls] == ["left" if dual else arm] * 2
            np.testing.assert_allclose(calls[0][2]["xyz"], [0.23, 0, 0.1], atol=1e-8)
            np.testing.assert_allclose(calls[0][2]["quaternion_xyzw"], [0, 0, 0, 1])
            assert calls[1][2]["mode"] == "close"
            assert not tk.solved()


@pytest.mark.parametrize(
    ("answer", "accepted"),
    [("", True), ("Y", True), ("yes", True), ("n", False), ("s", False)],
)
def test_confirm_command(monkeypatch, answer, accepted):
    monkeypatch.setattr("builtins.input", lambda _: answer)
    assert run_real_arx._confirm("right move_interpolated_pose") is accepted


def test_check_and_capture(station, tmp_path):
    config, calls, views, _ = station
    args = ["--config", str(config)]
    run_real_arx.main([*args, "--check"])
    run_real_arx.main([*args, "--output-dir", str(tmp_path / "obs")])
    assert (tmp_path / "obs/observation.json").is_file()
    check = json.loads((tmp_path / "obs/station_check.json").read_text())
    assert check["spacing_m"] == pytest.approx(0.6)
    assert check["mounts_general_m"]["right"] == [0, 0, 0]
    assert max(check["max_roundtrip_error_m"].values()) < 1e-10
    meta = json.loads(
        (tmp_path / "obs/third_person_calibration.json/00.json").read_text()
    )
    assert meta["depth_valid_ratio"] == 1.0
    assert meta["capture_attempts"] == 1
    views["head"]["serial"] = "unexpected"
    with closing(ArxStation(config, "left", "test")) as env:
        with pytest.raises(ValueError, match="serial"):
            env.capture()
        with pytest.raises(PermissionError):
            env.command("left", {}, "set_gripper", mode="open")
    assert not calls


@pytest.mark.parametrize(
    ("arm", "model", "turns"), [("right", "v2-s80", 40), ("dual", "base", 50)]
)
@pytest.mark.parametrize("confirm", [False, True])
def test_v2_episode_and_operator_verdict(
    station, tmp_path, monkeypatch, arm, model, turns, confirm
):
    config, calls, _, _ = station

    def response(client, **kwargs):
        assert kwargs["max_tokens"] == 8192 and kwargs["parallel_tool_calls"]
        call = {
            "id": "c1",
            "type": "function",
            "function": {
                "name": "execute_actions",
                "arguments": json.dumps(
                    {
                        "actions": [
                            {
                                "action": "set_gripper",
                                "opening": 1,
                                **({"arm": "left"} if arm == "dual" else {}),
                            }
                        ]
                    }
                ),
            },
        }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [call],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    if confirm:
        answers = iter(["", "s"])
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(run_real_franka, "_call_vlm", response)
    run_real_arx.main(
        [
            "--config",
            str(config),
            "--arm",
            arm,
            "--model",
            model,
            "--model-url",
            "http://127.0.0.1:30122/v1",
            "--confirm" if confirm else "--observe-only",
            "--output-dir",
            str(tmp_path / "run"),
        ]
    )
    outcome = json.loads((tmp_path / "run/outcome.json").read_text())
    assert (tmp_path / "run/conversation.json").is_file()
    rollout = outcome["rollout_config"]
    assert rollout["max_turns"] == turns
    assert rollout["max_parallel_read_calls"] == 8
    assert rollout["max_tokens"] == 8192
    assert rollout["sampling"] == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "seed": None,
    }
    if confirm:
        assert outcome["stop_reason"] == "operator_success"
        assert outcome["success"] and outcome["env_steps"] == 1
        assert [c[0] for c in calls] == ["left" if arm == "dual" else arm]
    else:
        assert outcome["stop_reason"] == "observe_only_before_action"
        assert not outcome["success"] and not calls


def test_uncertain_dispatch_is_never_replayed(station, monkeypatch):
    config, _, _, _ = station
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        reading = env.observe("right")
        attempted = []

        def timeout(method, **kwargs):
            attempted.append(method)
            raise TimeoutError

        monkeypatch.setattr(env.clients["right"].rpc, "call", timeout)
        result = env.command("right", reading, "set_gripper", mode="close")
        assert result["status"] == "execution_unknown" and not result["ok"]
        with pytest.raises(PermissionError):
            env.command("right", reading, "set_gripper", mode="close")
        assert attempted == ["env.set_gripper", "env.cancel"]


def test_stationary_contact_is_partial(station, monkeypatch):
    config, _, _, poses = station
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        with closing(
            RLToolkit(environment="real_arx", runtime_kwargs={"env": env})
        ) as tk:
            control = {"ready": False, "token": None}

            def state(t):
                return dict(
                    poses["right"]["state"],
                    observed_at_s=t,
                    gripper_position_rad=1,
                    joint_velocities_rad_s=[0] * 6,
                )

            replies = iter(
                [
                    poses["right"],
                    {
                        "status": "not_reached",
                        "command_sent": True,
                        "control": control,
                        "feedback": state(1),
                    },
                    dict(poses["right"], control=control, state=state(2)),
                    poses["right"]["control"],
                    dict(poses["right"], state=state(3)),
                ]
            )
            monkeypatch.setattr(
                env.clients["right"].rpc, "call", lambda *a, **kw: next(replies)
            )
            result = tk._primitives.set_gripper(0)
            assert result.data["reason"] == "blocked"
            assert env.allow_motion and not tk.solved()


@pytest.mark.parametrize("arm", ["right", "dual"])
@pytest.mark.parametrize("base_depth", [0.03, 0.008])
def test_tabletop_center_uses_visible_median_at_both_heights(station, arm, base_depth):
    config, calls, views, _ = station
    depth = np.zeros((48, 64), dtype="<f4")
    # This synthetic camera sits at table height, only 8 mm from the lowest points.
    settings = yaml.safe_load(config.read_text())
    settings["depth_range_m"] = {"head": [0.005, 5.0]}
    config.write_text(yaml.safe_dump(settings))
    # The lower surface dominates the median. The upper surface is centered at u=32.
    depth[20:29, 10:26] = base_depth
    depth[20:29, 27:38] = base_depth + 0.03
    rows, cols = np.nonzero(depth)
    median_x_cm = np.median((cols - 32) * depth[rows, cols] / 50) * 100
    views["head"]["depth_m_zlib"] = np.frombuffer(zlib.compress(depth.tobytes()), "u1")
    dual = arm == "dual"
    with (
        closing(ArxStation(config, arm, "test")) as env,
        closing(
            RLToolkit(
                environment="real_dual_arx" if dual else "real_arx",
                runtime_kwargs={"env": env},
            )
        ) as tk,
    ):
        tk.initial_observation()
        result = tk.execute_tool(
            "back_project",
            {
                "camera": "overview" if dual else "third_person",
                "step": 0,
                "box": [0, 0, 48, 64],
            },
        )
        np.testing.assert_allclose(
            result.data["world_xyz"],
            [median_x_cm, 0 if dual else 30, 100 * base_depth - 18],
            atol=0.01,
        )
    assert not calls


def test_wrist_pose_uses_measured_j6_without_tcp_offset(station):
    config, calls, _, poses = station
    with closing(ArxStation(config, "right", "task")) as env:
        frames = env.capture()
        np.testing.assert_allclose(
            np.array(frames["wrist"][2]["extrinsic_cam2world"])[:3, 3],
            [0.2, -0.3, 0.28],
        )
        np.testing.assert_allclose(
            frames["third_person"][2]["extrinsic_cam2world"], np.eye(4)
        )
        poses["right"]["can_port"] = "can1"
        with pytest.raises(ValueError, match="controller"):
            env.capture()
    assert not calls


def test_refused_confirmation_stops_whole_batch(station):
    config, calls, _, _ = station
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        with closing(
            RLToolkit(
                environment="real_arx",
                runtime_kwargs={"env": env, "confirm_move_fn": lambda command: False},
            )
        ) as tk:
            tk.execute_tool(
                "execute_actions",
                {
                    "actions": [
                        {"action": "set_gripper", "opening": 1},
                        {"action": "move_to", "xyz": [30, 0, 10]},
                    ]
                },
            )
            assert tk._primitives.ended and not tk.solved()
    assert not calls


def test_official_motion_over_http(station, monkeypatch):
    """Exercise the real facade, controller and token lifecycle without an SDK."""
    config, calls, views, poses = station
    state = SimpleNamespace(
        tcp_pose=np.array([0.2, 0, 0.1, 0, 0, 0, 1]),
        arm_joint_position=np.zeros(6),
        arm_joint_velocity=np.zeros(6),
        gripper_position=2.5,
    )

    def command_gripper(values):
        calls.append(float(values[0]))
        state.gripper_position = calls[-1]

    arm = SimpleNamespace(
        can_port="can3",
        arm_type=0,
        gripper_open=5.0,
        gripper_closed=0.0,
        get_state=lambda: state,
        command_gripper=command_gripper,
    )
    monkeypatch.setitem(
        sys.modules, "pyrealsense2", SimpleNamespace(stream=SimpleNamespace(color=1))
    )
    intr = SimpleNamespace(fx=50, fy=50, ppx=32, ppy=24, model="none", coeffs=[0] * 5)
    profile = SimpleNamespace(
        get_stream=lambda _: SimpleNamespace(
            as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: intr)
        )
    )
    cameras = {
        name: SimpleNamespace(
            camera_info=SimpleNamespace(serial_number=name, fps=30),
            profile=profile,
            get_observation=lambda **kw: {
                "frame": np.full((48, 64, 3), [1, 2, 3], dtype=np.uint8),
                "depth": np.ones((48, 64)),
            },
        )
        for name in views
    }

    def snapshot(after_s=None):
        return capture_observation(
            cameras,
            lambda: {"left": poses["left"], "right": facade.observe()},
            after_s=after_s,
        )

    facade = Arx5StatusFacade(
        arm, "right", motion=Arx5Motion(arm, None), get_observation=snapshot
    )
    with ExitStack() as stack:
        server = stack.enter_context(HttpRpcServer(("127.0.0.1", 0), facade._dispatch))
        Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        stack.callback(server.shutdown)
        path = config.parent / "station.yaml"
        cfg = yaml.safe_load(path.read_text())
        cfg["arms"]["right"]["endpoint"] = f"http://127.0.0.1:{server.server_port}"
        path.write_text(yaml.safe_dump(cfg))
        env = stack.enter_context(
            closing(ArxStation(config, "right", "test", allow_motion=True))
        )
        tk = stack.enter_context(
            closing(RLToolkit(environment="real_arx", runtime_kwargs={"env": env}))
        )
        before = env.observe("right")
        result = tk._primitives.move_to(xyz=[0.32, 0, 0.10])
        assert result.data["status"] == "ok"
        result = tk._primitives.set_gripper(0)
        assert result.data["status"] == "ok" and calls == [0.0]
        assert before["control"]["token"] != env.observe("right")["control"]["token"]
        assert tk._primitives.robot_state()["opening"] == 0
        assert env.capture()["wrist"][0][0, 0].tolist() == [3, 2, 1]


def test_ik_midpoint_stops_before_grasp(station, monkeypatch):
    config, calls, _, _ = station
    with closing(ArxStation(config, "right", "test", allow_motion=True)) as env:
        with closing(
            RLToolkit(environment="real_arx", runtime_kwargs={"env": env})
        ) as tk:

            def midpoint(method, before, **kwargs):
                calls.append(method)
                return {
                    "ok": True,
                    "status": "completed_ik_half_step",
                    "goal_reached": False,
                    "control": before["control"],
                    "command_sent": True,
                }

            monkeypatch.setattr(env.clients["right"], "command", midpoint)
            result = tk.execute_tool(
                "execute_actions",
                {
                    "actions": [
                        {"action": "move_to", "xyz": [35, 0, 10]},
                        {"action": "set_gripper", "opening": 0},
                    ]
                },
            )
            assert calls == ["move_interpolated_pose"]
            assert result.data["executed_count"] == 1


@pytest.mark.parametrize(
    ("first", "second", "opening", "explicit", "symmetry", "sent"),
    [
        ("prepared", None, 5, True, True, True),
        ("ik_rejected", "prepared", 5, True, True, True),
        ("ik_rejected", "ik_rejected", 5, True, True, False),
        ("ik_rejected", None, 0, True, True, False),
        ("ik_rejected", None, 2.5, True, True, False),
        ("ik_rejected", None, 5, False, True, False),
        ("ik_rejected", None, 5, True, False, False),
        ("joint_limit", None, 5, True, True, False),
    ],
)
def test_preview_before_confirmation(
    station, monkeypatch, first, second, opening, explicit, symmetry, sent
):
    from scipy.spatial.transform import Rotation

    config, calls, _, poses = station
    poses["right"]["state"]["gripper_position_rad"] = opening
    previews = []
    prompts = []
    if not symmetry:
        settings = yaml.safe_load(config.read_text())
        settings["parallel_jaw_symmetry"] = False
        config.write_text(yaml.safe_dump(settings))
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        assert env.parallel_jaw_symmetry is symmetry
        client = env.clients["right"]
        original = client.call

        def call(name, **params):
            if name != "preview_interpolated_pose":
                return original(name, **params)
            assert not prompts and not calls
            assert params["token"] == "right"
            previews.append(params)
            status = first if len(previews) == 1 else second
            return {"status": status, "failed_segment": 2}

        monkeypatch.setattr(client, "call", call)
        with closing(
            RLToolkit(
                environment="real_arx",
                runtime_kwargs={
                    "env": env,
                    "confirm_move_fn": lambda text: prompts.append(text) is None,
                },
            )
        ) as tk:
            result = tk._primitives.move_to(
                xyz=[0.187, 0.28, -0.05],
                orientation_rpy=[3.1416, 0, 0] if explicit else None,
            )
            assert tk._primitives.env_steps == int(sent)
            assert len(previews) == (2 if second else 1)
            assert len(calls) == len(prompts) == int(sent)
            if not sent:
                assert result.data["error"] == (second or first)
                assert "segment 2" in result.data["reason"]
                return
            assert result.data["status"] == "ok"
            assert calls[0][1] == "env.move_interpolated_pose"
            cmd = calls[0][2]
            assert cmd == previews[-1] and "tool_offset" not in cmd
            if second:
                assert "180 degrees" in prompts[0]
                assert result.data["reason"] == "parallel_jaw_flip"
                rotations = [
                    Rotation.from_quat(v["quaternion_xyzw"]).as_matrix()
                    for v in previews
                ]
                for candidate, rotation in zip(previews, rotations, strict=True):
                    np.testing.assert_allclose(
                        candidate["xyz"] + rotation @ env.offset,
                        [0.187, 0.28, -0.05],
                        atol=1e-10,
                    )
                np.testing.assert_allclose(
                    rotations[1] @ env.axes,
                    rotations[0] @ env.axes @ np.diag([-1, -1, 1]),
                    atol=1e-10,
                )


def test_rejected_preview_stops_before_gripper(station, monkeypatch):
    config, calls, _, poses = station
    poses["right"]["state"]["gripper_position_rad"] = 5.0
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        monkeypatch.setattr(
            env,
            "preview_pose",
            lambda *a, **kw: {"status": "ik_rejected", "failed_segment": 4},
        )
        with closing(
            RLToolkit(environment="real_arx", runtime_kwargs={"env": env})
        ) as tk:
            result = tk.execute_tool(
                "execute_actions",
                {
                    "actions": [
                        {
                            "action": "move_to",
                            "xyz": [18.7, 28, -5],
                            "orientation_rpy": [3.1416, 0, 0],
                        },
                        {"action": "set_gripper", "opening": 0},
                    ]
                },
            )
            assert result.data["stop_reason"] == "ik_rejected"
            assert "flipped" in result.data["results"][0]["reason"]
            assert not calls and tk._primitives.env_steps == 0


def test_rejected_replan_after_confirmation_does_not_retry(station, monkeypatch):
    config, calls, _, _ = station
    events = []

    def reject(name, before, **params):
        events.append(name)
        assert "tool_offset" not in params
        return {
            "status": "ik_rejected",
            "command_sent": False,
            "ok": False,
            "control": before["control"],
        }

    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        monkeypatch.setattr(env.clients["right"], "command", reject)
        with closing(
            RLToolkit(
                environment="real_arx",
                runtime_kwargs={
                    "env": env,
                    "confirm_move_fn": lambda text: events.append("confirm") is None,
                },
            )
        ) as tk:
            result = tk._primitives.move_to(
                xyz=[0.187, 0.28, -0.05], orientation_rpy=[3.1416, 0, 0]
            )
            assert result.data["error"] == "ik_rejected"
            assert events == ["confirm", "move_interpolated_pose"]
            assert not calls and tk._primitives.env_steps == 0


def _set_depth(view, depth):
    view["depth_m_zlib"] = np.frombuffer(
        zlib.compress(np.asarray(depth, dtype="<f4").tobytes()), "u1"
    )


def test_camera_depth_is_in_metres_and_masked_by_source(station):
    config, calls, views, _ = station
    settings = yaml.safe_load(config.read_text())
    settings["depth_range_m"] = {"head": [0.1, 2.0]}
    config.write_text(yaml.safe_dump(settings))
    depth = np.ones((48, 64), np.float32)
    depth[0, :10] = [0, -1, np.nan, np.inf, 6.5535, 65.535, 0.062, 2.1, 0.1, 2]
    for view in views.values():
        _set_depth(view, depth)
    with closing(ArxStation(config, "dual", "task")) as env:
        frames = env.capture()
        np.testing.assert_allclose(frames["overview"][1][0, :10], [0] * 8 + [0.1, 2])
        for wrist in ("left_wrist", "right_wrist"):
            np.testing.assert_allclose(
                frames[wrist][1][0, :10], [0] * 6 + [0.062, 2.1, 0.1, 2]
            )
            assert frames[wrist][2]["depth_valid_ratio"] == pytest.approx(
                1 - 6 / depth.size
            )
    assert not calls


@pytest.mark.parametrize(
    "bad",
    [
        {"wrist": [0.1, 1]},
        {"head": [0.1, 6.5535]},
        {"head": [0.5, 0.1]},
        {"head": [0, 1]},
    ],
)
def test_bad_depth_range_rejected_offline(station, bad):
    config, calls, _, _ = station
    settings = yaml.safe_load(config.read_text())
    settings["depth_range_m"] = bad
    config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="Expected"):
        run_real_arx.main(["--config", str(config), "--check"])
    assert not calls


@pytest.mark.parametrize("left_y", [-0.3, -0.6])
def test_check_rejects_coincident_or_reversed_mounts(station, left_y):
    config, calls, _, _ = station
    path = config.parent / "station.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["arms"]["left"]["table_from_base"][1][3] = left_y
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="mounts"):
        run_real_arx.main(["--config", str(config), "--check"])
    assert not calls


@pytest.mark.parametrize("recover", [True, False])
def test_initial_depth_retries_fresh_full_snapshots_only(station, monkeypatch, recover):
    config, calls, views, _ = station
    with closing(ArxStation(config, "right", "task")) as env:
        capture = env.snapshots.capture
        times = []

        def snapshot(after_s):
            times.append(after_s)
            good = recover and len(times) == 2
            _set_depth(
                views["right_wrist"], np.full((48, 64), 0.062 if good else 6.5535)
            )
            return capture(after_s=after_s)

        monkeypatch.setattr(env.snapshots, "capture", snapshot)
        if recover:
            frames = env.capture()
            assert frames["third_person"][2]["capture_attempts"] == 2
            assert frames["wrist"][2]["depth_valid_ratio"] == 1
            # A later occluded wrist does not trigger the startup loop.
            assert env.capture()["wrist"][2]["capture_attempts"] == 1
            assert len(times) == 3
        else:
            with pytest.raises(RuntimeError, match="right_wrist"):
                env.capture()
            assert len(times) == 4
        assert times[0] is None and times[1] > 0
    assert not calls


@pytest.mark.parametrize(
    ("col", "valid", "edges"),
    [(54, 43, ["right"]), (5, 43, []), (54, 100, ["right"]), (5, 100, [])],
)
def test_mask_quality_is_visible_in_single_and_batched_measurements(
    station, col, valid, edges
):
    config, calls, views, _ = station
    mask = np.zeros((48, 64), bool)
    mask[5:15, col : col + 10] = True
    depth = np.ones(mask.shape)
    depth[mask] = np.arange(100) < valid
    _set_depth(views["head"], depth)
    detection = SimpleNamespace(found=True, mask=mask, box=None)
    sam = SimpleNamespace(segment=lambda *a, **kw: detection)
    with (
        closing(ArxStation(config, "right", "task")) as env,
        closing(
            RLToolkit(
                environment="real_arx", runtime_kwargs={"env": env, "sam3_client": sam}
            )
        ) as tk,
    ):
        tk.initial_observation()
        seg = ("segment", {"prompt": "plate"})
        first = tk.execute_tool(*seg)
        bp = ("back_project", {"mask_id": first.data["mask_id"]})
        for result in [
            first,
            tk.execute_tool(*bp),
            *tk.execute_readonly_batch([seg, bp]),
        ]:
            assert result.data["mask_edges"] == edges
            assert result.data["depth_valid_ratio"] == valid / 100
            assert ("geometry_warning" in result.data) == (bool(edges) or valid < 50)
            assert result.data["world_xyz"] == first.data["world_xyz"]
    assert not calls


@pytest.mark.parametrize("arm", ["right", "dual"])
@pytest.mark.parametrize(
    "case",
    ["last", "first", "stale", "loaded", "edge", "wrong_xy", "tilted", "low", "non_ik"],
)
def test_hover_preview_never_dispatches_or_changes_request(
    station, monkeypatch, arm, case
):
    from scipy.spatial.transform import Rotation

    config, calls, views, poses = station
    poses["right"]["state"]["gripper_position_rad"] = 2.5 if case == "loaded" else 5.0
    mask = np.zeros((48, 64), bool)
    mask[19:30, 27:38] = True
    if case == "edge":
        mask[0, 32] = True
    _set_depth(views["head"], np.full(mask.shape, 0.06))
    detection = SimpleNamespace(found=True, mask=mask, box=None)
    sam = SimpleNamespace(segment=lambda *a, **kw: detection)
    previews = []
    confirms = []
    dual = arm == "dual"
    side = {"arm": "right"} if dual else {}
    with (
        closing(ArxStation(config, arm, "task", allow_motion=True)) as env,
        closing(
            RLToolkit(
                environment="real_dual_arx" if dual else "real_arx",
                runtime_kwargs={
                    "env": env,
                    "sam3_client": sam,
                    "confirm_move_fn": lambda msg: confirms.append(msg),
                },
            )
        ) as tk,
    ):

        def preview(name, **params):
            assert name == "preview_interpolated_pose" and params["token"] == "right"
            wrist = Rotation.from_quat(params["quaternion_xyzw"])
            center = params["xyz"] + wrist.apply(env.offset)
            previews.append(center)
            if (
                case == "first"
                and len(previews) == 3
                or case == "last"
                and len(previews) == 8
            ):
                return {"status": "prepared"}
            return {
                "status": "joint_limit" if case == "non_ik" else "ik_rejected",
                "failed_segment": 4,
            }

        tk.initial_observation()
        seg = tk.execute_tool("segment", {"prompt": "cube"})
        assert seg.data["top_z_cm"] == pytest.approx(-12)
        if case == "stale":
            tk._primitives.record_observation()
        monkeypatch.setattr(env.clients["right"], "call", preview)
        target = [
            4 if case == "wrong_xy" else 0,
            0 if dual else 30,
            -8 if case == "low" else 0,
        ]
        rot = [2.4 if case == "tilted" else np.pi, 0, 0]
        result = tk.execute_tool(
            "execute_actions",
            {
                "actions": [
                    dict(action="move_to", xyz=target, orientation_rpy=rot, **side),
                    dict(action="set_gripper", opening=0, **side),
                ]
            },
        )
        assert result.data["stop_reason"] == (
            "joint_limit" if case == "non_ik" else "ik_rejected"
        )
        reason = result.data["results"][0]["reason"]
        if case in {"last", "first"}:
            zs = (
                [0, 0, -0.05, -0.05, -0.06, -0.06, -0.07, -0.07]
                if case == "last"
                else [0, 0, -0.05]
            )
            np.testing.assert_allclose(previews, [[0, 0.30, z] for z in zs], atol=1e-7)
            assert (
                "Z=-7.00 cm (flipped" if case == "last" else "Z=-5.00 cm (requested"
            ) in reason
        else:
            assert len(previews) == (1 if case in {"loaded", "non_ik"} else 2)
            assert "IK preview passed" not in reason
        assert not calls and not confirms and tk._primitives.env_steps == 0


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "loaded",
        "low",
        "descent",
        "position",
        "rotation",
        "tcp",
        "moving",
        "stale",
        "drift",
        "unknown",
        "changed_grip",
    ],
)
def test_pose_recheck_verifies_feedback_without_resending(station, monkeypatch, case):
    from scipy.spatial.transform import Rotation

    config, calls, _, poses = station
    original = poses["right"]
    opening = 2.5 if case == "loaded" else 5.0
    original["state"]["gripper_position_rad"] = opening
    blocked = {"ready": False, "token": None}
    sent = []
    target = [
        0.32 if case == "descent" else 0.37,
        0,
        {"low": -0.12, "descent": 0.02}.get(case, 0.1),
    ]
    with (
        closing(ArxStation(config, "right", "task", allow_motion=True)) as env,
        closing(RLToolkit(environment="real_arx", runtime_kwargs={"env": env})) as tk,
    ):
        # A 0.029 rad rotation at 120 mm displaces the TCP by about 3.5 mm.
        def state(t):
            delta = {"position": 0.006, "tcp": 0.002}.get(case, 0.0)
            if case == "drift" and t == 3:
                delta = 0.010
            return dict(
                original["state"],
                observed_at_s=t,
                tcp_xyz_m=[target[0] - 0.12, delta, target[2]],
                tcp_quaternion_xyzw=Rotation.from_euler(
                    "z", 0.06 if case == "rotation" else 0.029
                )
                .as_quat()
                .tolist(),
                joint_velocities_rad_s=[0.2 if case == "moving" else 0] * 6,
                gripper_position_rad=3.0
                if case == "changed_grip" and t > 1
                else opening,
            )

        def rpc(method, **kw):
            sent.append(method)
            if method == "env.observe":
                if len(sent) == 1:
                    return original
                if "env.acknowledge_unsettled" in sent:
                    return dict(original, state=state(3))
                return dict(
                    original, state=state(1 if case == "stale" else 2), control=blocked
                )
            if method == "env.preview_interpolated_pose":
                return {"status": "prepared"}
            if method == "env.move_interpolated_pose":
                if case == "unknown":
                    return {
                        "status": "execution_unknown",
                        "ok": False,
                        "command_sent": None,
                    }
                return {
                    "status": "not_reached",
                    "feedback": state(1),
                    "control": blocked,
                    "command_sent": True,
                    "ok": False,
                }
            assert method == "env.acknowledge_unsettled"
            return original["control"]

        monkeypatch.setattr(env.clients["right"].rpc, "call", rpc)
        out = tk._primitives.move_to(xyz=target).data
        assert sent.count("env.move_interpolated_pose") == 1
        assert sent.count("env.acknowledge_unsettled") == int(case in {"ok", "drift"})
        assert env.allow_motion == (case == "ok")
        if case == "ok":
            assert (
                out["status"] == "ok" and out["reason"] == "completed_within_tolerance"
            )
            assert out["position_error_m"] == pytest.approx(0.00348, abs=1e-6)
            assert out["rotation_error_rad"] == pytest.approx(0.029)
            assert sent[-1] == "env.observe" and tk._primitives.env_steps == 1
        else:
            assert out["error"] == (
                "execution_unknown" if case in {"drift", "unknown"} else "not_reached"
            )
            assert tk._primitives.ended
    assert not calls


@pytest.mark.parametrize(
    "case",
    [
        "lift",
        "no_release",
        "stale_token",
        "other_arm",
        "sideways",
        "rotate",
        "low_goal",
        "below_clearance",
        "drift",
        "moving",
        "grip_changed",
        "large_error",
    ],
)
def test_recheck_low_lift_only_after_verified_release(station, monkeypatch, case):
    config, calls, _, poses = station
    side = "right"
    reading = poses[side]
    # Base at +180 mm. J6 and grasp TCP have the same Z in this fixture.
    reading["state"]["tcp_xyz_m"] = [0.1136, 0.1736, -0.1195]
    blocked = {"ready": False, "token": None}
    methods = []
    sent = {}
    goal_z = {"low_goal": -0.09, "below_clearance": -0.079}.get(case, -0.05)
    target = [0.245 if case == "sideways" else 0.234, 0.174, goal_z]

    def feedback(t):
        drop = (
            0.006 if case == "large_error" or (case == "drift" and t == 3) else 0.0035
        )
        return dict(
            reading["state"],
            observed_at_s=t,
            # Match the commanded pose except for Z, even on rejected paths.
            tcp_xyz_m=[*sent["xyz"][:2], sent["xyz"][2] - drop],
            tcp_quaternion_xyzw=sent["quaternion_xyzw"],
            joint_velocities_rad_s=[0.2 if case == "moving" else 0.0] * 6,
            gripper_position_rad=3 if case == "grip_changed" and t > 1 else 5,
        )

    def rpc(method, **kwargs):
        methods.append(method)
        if method == "env.observe":
            if "env.move_interpolated_pose" not in methods:
                return reading
            if "env.acknowledge_unsettled" in methods:
                return dict(reading, state=feedback(3))
            return dict(reading, state=feedback(2), control=blocked)
        if method == "env.set_gripper":
            assert kwargs["kwargs"]["mode"] == "open"
            return {
                "ok": True,
                "status": "completed",
                "command_sent": True,
                "control": {"ready": True, "token": "released"},
            }
        if method == "env.preview_interpolated_pose":
            return {"status": "prepared"}
        if method == "env.move_interpolated_pose":
            sent.update(kwargs["kwargs"])
            return {
                "ok": False,
                "status": "not_reached",
                "command_sent": True,
                "control": blocked,
                "feedback": feedback(1),
            }
        assert method == "env.acknowledge_unsettled"
        return reading["control"]

    with (
        closing(ArxStation(config, "dual", "task", allow_motion=True)) as env,
        closing(
            RLToolkit(environment="real_dual_arx", runtime_kwargs={"env": env})
        ) as tk,
    ):
        for client in env.clients.values():
            monkeypatch.setattr(client.rpc, "call", rpc)
        if case != "no_release":
            release_side = "left" if case == "other_arm" else side
            env.command(release_side, poses[release_side], "set_gripper", mode="open")
        reading["control"]["token"] = "changed" if case == "stale_token" else "released"
        reading["state"]["gripper_position_rad"] = 5
        # In dual mode the shared origin is 300 mm to the left of the right mount.
        target[1] -= 0.30
        out = tk._primitives.move_to(
            xyz=target,
            arm=side,
            orientation_rpy=[0, 0, 0] if case == "rotate" else None,
        ).data
        assert methods.count("env.move_interpolated_pose") == 1
        assert methods.count("env.acknowledge_unsettled") == int(
            case in {"lift", "drift"}
        )
        assert env.allow_motion == (case == "lift")
        if case == "lift":
            assert (
                out["status"] == "ok" and out["reason"] == "completed_within_tolerance"
            )
            assert out["position_error_m"] == pytest.approx(0.0035)
            assert methods[-1] == "env.observe"
        else:
            assert out["error"] == (
                "execution_unknown" if case == "drift" else "not_reached"
            )
            if case in {
                "no_release",
                "other_arm",
                "stale_token",
                "sideways",
                "rotate",
                "low_goal",
                "below_clearance",
                "large_error",
            }:
                assert methods[-1] == "env.move_interpolated_pose"
    assert not calls


@pytest.mark.parametrize(
    "case",
    [
        "deep",
        "adequate",
        "release",
        "other_arm",
        "missing",
        "sparse",
        "edge",
        "uneven",
        "slip",
        "stale",
        "excessive",
        "diagonal",
        "tilt",
        "cancel",
        "ik",
    ],
)
def test_placement_depth_before_motion(station, monkeypatch, case):
    from robots.arx5.observation import pose_matrix
    from robots.rl.perception import CameraCapture

    config, calls, _, poses = station
    confirmations = []
    previews = []
    sent = []
    side = "right"
    with (
        closing(ArxStation(config, "dual", "task", allow_motion=True)) as env,
        closing(
            RLToolkit(
                environment="real_dual_arx",
                runtime_kwargs={
                    "env": env,
                    "confirm_move_fn": lambda msg: (
                        confirmations.append(msg)
                        or (case != "cancel" or "set_gripper" in msg)
                    ),
                },
            )
        ) as tk,
    ):
        primitives = tk._primitives
        down = np.diag([1.0, -1.0, -1.0])

        def state(x, z, opening):
            w = env.wrist_pose(side, np.array([x, -0.15, z]), down)
            return {
                "tcp_xyz_m": w["xyz"],
                "tcp_quaternion_xyzw": w["quaternion_xyzw"],
                "gripper_position_rad": opening,
            }

        loopback = env.clients[side].rpc.call

        def rpc(method, **kwargs):
            if method == "env.get_observation":
                return loopback(method, **kwargs)
            params = kwargs.get("kwargs", {})
            if method == "env.observe":
                return poses[side]
            if method == "env.set_gripper":
                closed = params["mode"] == "close"
                return {
                    "status": "stationary_contact" if closed else "completed",
                    "ok": True,
                    "command_sent": True,
                    "control": poses[side]["control"],
                    "feedback": state(0.20, 0.05, 2.85 if closed else 5),
                }
            if method == "env.preview_interpolated_pose":
                previews.append(params)
                return {"status": "ik_rejected" if case == "ik" else "prepared"}
            assert method == "env.move_interpolated_pose"
            sent.append(params)
            return {
                "status": "completed",
                "ok": True,
                "command_sent": True,
                "control": poses[side]["control"],
            }

        monkeypatch.setattr(env.clients[side].rpc, "call", rpc)
        poses[side]["state"] = state(0.20, 0.05, 5)
        assert primitives.set_gripper(0, arm=side).data["reason"] == "blocked"
        if case == "release":
            primitives.set_gripper(1, arm=side)
        poses[side]["state"] = state(
            0.25 if case == "diagonal" else 0.30,
            0.13,
            3.2 if case == "slip" else 5 if case == "release" else 2.8,
        )
        primitives.record_observation()

        x, y = np.mgrid[-0.012:0.013:0.002, -0.012:0.013:0.002]
        source = np.stack([x + 0.2, y - 0.15, np.full_like(x, 0.001)], axis=-1)
        dest = source + [0.10, 0, 0.005]
        if case == "sparse":
            dest[2:] = np.nan
        if case == "edge":
            dest[x < 0] = np.nan
        if case == "uneven":
            dest[x > 0, 2] += 0.012
        if case == "stale":
            primitives.env_steps += 1
        # The payload can obscure part of the view from above.
        world = np.vstack([source, dest, dest[:3] + [0, 0, 0.12]])
        primitives.latest_snapshot.cameras["overview"] = CameraCapture(
            None, None, world if case != "missing" else None
        )
        confirmations.clear()
        if case == "other_arm":
            out = primitives.move_to([0.3, 0.15, -0.14], arm="left").data
            assert out["status"] == "ok" and len(calls) == 1 and "reason" not in out
            return
        z = {"adequate": -0.12, "excessive": -0.16}.get(case, -0.14)
        target = [0.30, -0.15, z]
        out = primitives.move_to(
            target, arm=side, orientation_rpy=[2.4, 0, 0] if case == "tilt" else None
        ).data
        assert target == [0.30, -0.15, z]
        if case not in {"deep", "adequate", "release", "cancel", "ik"}:
            assert out["error"] == "placement_depth_unverified"
            assert not previews and not confirmations and not sent
            return
        assert len(previews) == 1
        preview = previews[0]
        tcp, tool = env.tcp_pose(
            side,
            pose_matrix(
                {
                    "tcp_xyz_m": preview["xyz"],
                    "tcp_quaternion_xyzw": preview["quaternion_xyzw"],
                }
            ),
        )
        expected = z if case in {"adequate", "release"} else -0.121
        np.testing.assert_allclose(tcp, [0.3, -0.15, 0.18 + expected], atol=1e-8)
        np.testing.assert_allclose(tool, down, atol=1e-8)
        if case == "ik":
            assert out["error"] == "ik_rejected" and not sent and not confirmations
            return
        assert len(confirmations) == 1
        if case == "cancel":
            assert out["error"] == "operator_cancelled" and not sent
            return
        assert out["status"] == "ok" and sent == previews
        if case == "deep":
            assert out["reason"] == "placement_z_adjusted from -14.00 to -12.10 cm"
            assert out["reason"] in confirmations[0]
        else:
            assert "reason" not in out


@pytest.mark.parametrize(
    "case",
    [
        "lift",
        "carry",
        "at_limit",
        "correction",
        "larger_turn",
        "lower",
        "too_low",
        "low_sideways",
        "stale_contact",
        "slip_before",
        "slip_during",
        "slip_after",
        "moving",
        "error",
        "rotate",
    ],
)
def test_loaded_travel_recheck(station, monkeypatch, case):
    config, calls, _, poses = station
    reading = poses["right"]
    blocked = {"ready": False, "token": None}
    methods = []
    high = case in {"carry", "lower"}
    pickup_z = -0.119 if case == "too_low" else -0.1304
    pose = dict(reading["state"], tcp_xyz_m=[0.0775, 0.348, pickup_z])
    reading["state"] = dict(pose, gripper_position_rad=5)
    goal_z = -0.05 if high else -0.0799
    goal_x = 0.25 if high or case == "low_sideways" else 0.198
    sent = {}

    def feedback(t):
        lifting = "env.move_interpolated_pose" in methods
        state = dict(
            pose,
            observed_at_s=t,
            joint_velocities_rad_s=[0] * 6,
            gripper_position_rad=2.935,
        )
        if lifting:
            slip = (case == "slip_during" and t == 2) or (
                case == "slip_after" and t == 3
            )
            drop = {"error": 0.0051, "at_limit": 0.005}.get(case, 0.0042)
            state.update(
                tcp_xyz_m=[*sent["xyz"][:2], sent["xyz"][2] - drop],
                tcp_quaternion_xyzw=sent["quaternion_xyzw"],
                joint_velocities_rad_s=[0.2 if case == "moving" else 0] * 6,
                gripper_position_rad=2.6 if slip else 2.855,
            )
        return state

    def rpc(method, **kwargs):
        methods.append(method)
        ready = {"ready": True, "token": f"step-{len(sent)}"}
        if method == "env.observe":
            verified = methods[-2] == "env.acknowledge_unsettled"
            return dict(
                reading,
                state=feedback(3 if verified else 2),
                control=ready if verified else blocked,
            )
        if method == "env.acknowledge_unsettled":
            return ready
        if method == "env.move_interpolated_pose":
            sent.update(kwargs["kwargs"])
            if high and kwargs["kwargs"]["token"] != "high":
                return {
                    "ok": True,
                    "status": "completed",
                    "command_sent": True,
                    "control": {"ready": True, "token": "high"},
                    "feedback": feedback(1),
                }
        else:
            assert method == "env.set_gripper"
        return {
            "ok": False,
            "command_sent": True,
            "status": "not_reached",
            "feedback": feedback(1),
            "control": blocked,
        }

    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        monkeypatch.setattr(env.clients["right"].rpc, "call", rpc)
        close = env.command("right", reading, "set_gripper", mode="close")
        assert close["status"] == "stationary_contact"
        before = dict(reading, state=close["feedback"], control=close["control"])
        if high:
            lift = env.command(
                "right",
                before,
                "move_interpolated_pose",
                xyz=[0.078, 0.349, -0.040 if case == "lower" else -0.0458],
                quaternion_xyzw=[0, 0, 0, 1],
            )
            before = dict(reading, state=lift["feedback"], control=lift["control"])
        if case == "stale_contact":
            before["control"]["token"] = "different"
        if case == "slip_before":
            before["state"]["gripper_position_rad"] = 2.65
        methods.clear()
        turn = np.deg2rad(
            {"correction": 1.8, "larger_turn": 3.1, "rotate": 180}.get(case, 0)
        )
        out = env.command(
            "right",
            before,
            "move_interpolated_pose",
            xyz=[goal_x - 0.12, 0.349, goal_z],
            quaternion_xyzw=[np.sin(turn / 2), 0, 0, np.cos(turn / 2)],
        )
        accepted = case in {"lift", "carry", "at_limit", "correction"}
        assert out["status"] == (
            "completed_within_tolerance"
            if accepted
            else "execution_unknown"
            if case == "slip_after"
            else "not_reached"
        )
        assert methods.count("env.move_interpolated_pose") == 1
        assert methods.count("env.acknowledge_unsettled") == int(
            accepted or case == "slip_after"
        )
        assert env.allow_motion == accepted
    assert not calls


@pytest.mark.parametrize(
    "case",
    [
        "retry",
        "flipped",
        "explicit",
        "high",
        "stale",
        "token",
        "loaded",
        "other_xy",
        "cancel",
        "lost_ik",
        "dual",
        "other_arm",
    ],
)
def test_retried_hover_uses_verified_orientation(station, monkeypatch, case):
    from scipy.spatial.transform import Rotation

    config, calls, views, poses = station
    dual = case in {"dual", "other_arm"}
    side = {"arm": "right"} if dual else {}
    for reading in poses.values():
        reading["state"]["gripper_position_rad"] = 5
    mask = np.zeros((48, 64), bool)
    mask[19:30, 27:38] = True
    _set_depth(views["head"], np.full(mask.shape, 0.06))
    sam = SimpleNamespace(
        segment=lambda *a, **kw: SimpleNamespace(found=True, mask=mask, box=None)
    )
    previews = []
    confirms = []
    with (
        closing(
            ArxStation(config, "dual" if dual else "right", "task", allow_motion=True)
        ) as env,
        closing(
            RLToolkit(
                environment="real_dual_arx" if dual else "real_arx",
                runtime_kwargs={
                    "env": env,
                    "sam3_client": sam,
                    "confirm_move_fn": lambda msg: (
                        confirms.append(msg) or case != "cancel"
                    ),
                },
            )
        ) as tk,
    ):
        tk.initial_observation()
        tk.execute_tool("segment", {"prompt": "cube"})
        client = env.clients["right"]
        original = client.call
        success_index = 4 if case == "flipped" else 3

        def call(name, **params):
            if name != "preview_interpolated_pose":
                return original(name, **params)
            previews.append(params)
            if len(previews) < success_index or (
                case == "lost_ik" and len(previews) > success_index
            ):
                return {"status": "ik_rejected", "failed_segment": 4}
            return {"status": "prepared"}

        monkeypatch.setattr(client, "call", call)
        y = 0 if dual else 30
        requested = [np.pi, 0, 1.556]

        def move(xyz, **options):
            return tk.execute_tool(
                "execute_actions",
                {"actions": [dict(action="move_to", xyz=xyz, **side, **options)]},
            ).data["results"][0]

        rejected = move([0, y, 5], orientation_rpy=requested)
        assert rejected["error"] == "ik_rejected"
        assert "orientation_rpy=" in rejected["reason"]
        assert len(previews) == success_index and not confirms and not calls
        if case == "high":
            blocked = move([0, y, 5.53])
            assert blocked["error"] == "approach_orientation_missing"
            assert not calls and not confirms and len(previews) == success_index
        if case == "stale":
            tk._primitives.record_observation()
        if case == "loaded":
            poses["right"]["state"]["gripper_position_rad"] = 2.8
        if case == "token":
            poses["right"]["control"]["token"] = "changed"
            # The fixture uses the side as a token on the wire.
            monkeypatch.setattr(
                client,
                "command",
                lambda *a, **kw: {
                    "command_sent": True,
                    "status": "completed",
                    "ok": True,
                    "control": poses["right"]["control"],
                },
            )
        if case == "other_arm":
            side["arm"] = "left"
        xyz = [3 if case == "other_xy" else 0, y, -5.15]
        out = move(
            xyz, **({"orientation_rpy": [np.pi, 0, 0]} if case == "explicit" else {})
        )
        if case == "lost_ik":
            assert out["error"] == "ik_rejected" and not calls and not confirms
            repeated = move(xyz)
            assert repeated["error"] == "ik_rejected" and not calls
            assert previews[-1] == previews[-2]
            return
        assert len(confirms) == 1
        if case == "cancel":
            assert out["error"] == "operator_cancelled" and not calls
            return
        assert out["status"] == "ok"
        if case == "token":
            assert "reason" not in out
            np.testing.assert_allclose(previews[-1]["quaternion_xyzw"], [0, 0, 0, 1])
            return
        assert len(calls) == 1
        cmd = calls[0][2]
        if case != "other_arm":
            assert previews[-1] == cmd
        wrist = Rotation.from_quat(cmd["quaternion_xyzw"]).as_matrix()
        restored = case in {"retry", "flipped", "high", "dual"}
        if restored:
            np.testing.assert_allclose(
                wrist,
                Rotation.from_quat(
                    previews[success_index - 1]["quaternion_xyzw"]
                ).as_matrix(),
                atol=1e-8,
            )
            assert (
                "hover_orientation_restored" in out["reason"]
                and out["reason"] in confirms[0]
            )
            np.testing.assert_allclose(
                cmd["xyz"] + wrist @ env.offset,
                [0, 0.3, -0.0515],
                atol=1e-8,
            )
        elif case == "explicit":
            np.testing.assert_allclose(
                wrist @ env.axes, np.diag([1, -1, -1]), atol=1e-8
            )
        else:
            np.testing.assert_allclose(wrist, np.eye(3), atol=1e-8)
            assert "reason" not in out


@pytest.mark.parametrize(
    "dx,dz,accepted",
    [
        (0.0034, 0.0046, True),
        (0, 0.008, True),
        (0, 0.0081, False),
        (0.0051, 0.001, False),
    ],
)
def test_open_travel_allows_more_vertical_error(station, monkeypatch, dx, dz, accepted):
    config, calls, _, poses = station
    reading = poses["right"]
    reading["state"]["gripper_position_rad"] = 5
    blocked = {"ready": False, "token": None}
    methods = []

    def state(t):
        return dict(
            reading["state"],
            observed_at_s=t,
            joint_velocities_rad_s=[0] * 6,
            tcp_xyz_m=[0.12 - dx, 0.27, -0.0484 - dz],
        )

    def rpc(method, **kwargs):
        methods.append(method)
        if method == "env.move_interpolated_pose":
            return {
                "status": "not_reached",
                "ok": False,
                "command_sent": True,
                "feedback": state(1),
                "control": blocked,
            }
        if method == "env.acknowledge_unsettled":
            return reading["control"]
        assert method == "env.observe"
        verified = "env.acknowledge_unsettled" in methods
        return dict(
            reading,
            state=state(3 if verified else 2),
            control=reading["control"] if verified else blocked,
        )

    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        monkeypatch.setattr(env.clients["right"].rpc, "call", rpc)
        out = env.command(
            "right",
            reading,
            "move_interpolated_pose",
            xyz=[0.12, 0.27, -0.0484],
            quaternion_xyzw=[0, 0, 0, 1],
        )
        assert out["status"] == (
            "completed_within_tolerance" if accepted else "not_reached"
        )
        assert methods.count("env.move_interpolated_pose") == 1
        assert methods.count("env.acknowledge_unsettled") == int(accepted)
    assert not calls


@pytest.mark.parametrize(
    "case",
    ["return", "dual", "fallback", "denied", "hover", "loaded", "disabled", "hold"],
)
def test_return_prefers_short_equivalent_wrist_turn(station, monkeypatch, case):
    from scipy.spatial.transform import Rotation

    config, calls, _, poses = station
    dual = case == "dual"
    side = "left" if dual else "right"
    previews = []
    confirmations = []
    # Measured pose just after release and retreat in the 23:50 episode.
    start = Rotation.from_euler("xyz", [-3.109, 0.003, 3.104])
    requested = Rotation.from_euler("xyz", [3.1416, 0, 0])
    with closing(
        ArxStation(config, "dual" if dual else side, "task", allow_motion=True)
    ) as env:
        env.parallel_jaw_symmetry = case != "disabled"
        current = env.coordinates.world_position(np.array([0.2255, 0.1788, -0.0224]))
        pose = env.wrist_pose(side, current, start.as_matrix())
        poses[side]["state"].update(
            tcp_xyz_m=pose["xyz"],
            tcp_quaternion_xyzw=pose["quaternion_xyzw"],
            gripper_position_rad=2.8 if case == "loaded" else 5,
        )
        client = env.clients[side]
        original = client.call

        def call(name, **params):
            if name != "preview_interpolated_pose":
                return original(name, **params)
            assert not calls and not confirmations
            previews.append(params)
            if (case == "fallback" and len(previews) == 1) or (
                case == "hover" and len(previews) <= 2
            ):
                return {"status": "ik_rejected", "failed_segment": 3}
            if case == "denied":
                return {"status": "joint_limit"}
            return {"status": "prepared"}

        monkeypatch.setattr(client, "call", call)
        with closing(
            RLToolkit(
                environment="real_dual_arx" if dual else "real_arx",
                runtime_kwargs={
                    "env": env,
                    "confirm_move_fn": lambda prompt: (
                        confirmations.append(prompt) is None
                    ),
                },
            )
        ) as tk:
            if case == "hover":
                monkeypatch.setattr(
                    tk._primitives, "_matched_top", lambda target: -0.1184
                )
            target = [0.2, 0.15, 0.02]
            out = tk._primitives.move_to(
                xyz=target,
                arm=side,
                orientation_rpy=None if case == "hold" else [3.1416, 0, 0],
            ).data
            tools = []
            for preview in previews:
                wrist = Rotation.from_quat(preview["quaternion_xyzw"]).as_matrix()
                tools.append(
                    Rotation.from_matrix(env.bases[side][:3, :3] @ wrist @ env.axes)
                )
            if case in {"loaded", "disabled", "hold"}:
                assert len(previews) == 1 and "reason" not in out
                expected = start if case == "hold" else requested
                assert (tools[0].inv() * expected).magnitude() < 1e-8
                return
            assert np.rad2deg((start.inv() * tools[0]).magnitude()) == pytest.approx(
                2.858, abs=0.01
            )
            np.testing.assert_allclose(
                tools[0].as_matrix(),
                requested.as_matrix() @ np.diag([-1, -1, 1]),
                atol=1e-8,
            )
            if case == "denied":
                assert len(previews) == 1 and out["error"] == "joint_limit"
                assert (
                    "flipped joint_limit" in out["reason"]
                    and not calls
                    and not confirmations
                )
                return
            if case == "hover":
                assert len(previews) == 3 and not calls and not confirmations
                assert "Z=-4.84 cm (flipped" in out["reason"]
                assert (tools[0].inv() * tools[2]).magnitude() < 1e-8
                return
            assert len(calls) == len(confirmations) == 1
            assert calls[0][2] == previews[-1] and out["status"] == "ok"
            actual = previews[-1]
            center = actual["xyz"] + Rotation.from_quat(
                actual["quaternion_xyzw"]
            ).apply(env.offset)
            np.testing.assert_allclose(
                env.bases[side][:3, :3] @ center + env.bases[side][:3, 3],
                env.coordinates.world_position(np.array(target)),
                atol=1e-8,
            )
            if case == "fallback":
                assert len(previews) == 2 and "reason" not in out
                assert (tools[1].inv() * requested).magnitude() < 1e-8
            else:
                assert len(previews) == 1 and out["reason"] == "parallel_jaw_flip"


@pytest.mark.parametrize(
    "case", ["held", "pure_turn", "disabled", "rejected", "declined"]
)
def test_transport_resolves_equivalent_target_once(station, monkeypatch, case):
    from scipy.spatial.transform import Rotation

    config, calls, _, poses = station
    reading = poses["right"]
    prompts = []
    previews = []
    start = Rotation.from_euler("xyz", [-3.119, 0.011, 3.123])
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        env.parallel_jaw_symmetry = case != "disabled"
        xyz = env.coordinates.world_position(np.array([0.2097, 0.1689, -0.0511]))
        pose = env.wrist_pose("right", xyz, start.as_matrix())
        reading["state"].update(
            tcp_xyz_m=pose["xyz"],
            tcp_quaternion_xyzw=pose["quaternion_xyzw"],
            gripper_position_rad=5.0,
        )
        client = env.clients["right"]
        original = client.call

        def call(name, **kw):
            if name == "set_gripper":
                return {
                    "status": "stationary_contact",
                    "command_sent": True,
                    "ok": True,
                    "control": reading["control"],
                    "feedback": dict(reading["state"], gripper_position_rad=3.01),
                }
            if name == "preview_interpolated_pose":
                previews.append(kw)
                return {"status": "ik_rejected" if case == "rejected" else "prepared"}
            return original(name, **kw)

        monkeypatch.setattr(client, "call", call)
        with closing(
            RLToolkit(
                environment="real_arx",
                runtime_kwargs={
                    "env": env,
                    "confirm_move_fn": lambda msg: (
                        prompts.append(msg)
                        or case != "declined"
                        or "set_gripper" in msg
                    ),
                },
            )
        ) as tk:
            prim = tk._primitives
            assert prim.set_gripper(0).data["reason"] == "blocked"
            reading["state"]["gripper_position_rad"] = 2.855
            prompts.clear()
            target = None if case == "pure_turn" else [0.21, 0.17, 0]
            out = prim.move_to(xyz=target, orientation_rpy=[3.1416, 0, 0]).data
            assert len(previews) == 1
            cmd = previews[0]
            wrist = Rotation.from_quat(cmd["quaternion_xyzw"])
            turn = (
                start.inv() * Rotation.from_matrix(wrist.as_matrix() @ env.axes)
            ).magnitude()
            if case in {"pure_turn", "disabled"}:
                assert np.rad2deg(turn) > 175 and "reason" not in out
            else:
                assert np.rad2deg(turn) == pytest.approx(1.796, abs=0.01)
                np.testing.assert_allclose(
                    cmd["xyz"] + wrist.apply(env.offset), target, atol=1e-8
                )
            if case == "rejected":
                assert out["error"] == "ik_rejected" and not calls and not prompts
            elif case == "declined":
                assert out["error"] == "operator_cancelled" and not calls
            else:
                assert len(calls) == len(prompts) == 1 and calls[0][2] == cmd
                if case == "held":
                    assert out["reason"] == "parallel_jaw_flip"


@pytest.mark.parametrize(
    "case",
    [
        "direct",
        "near",
        "left",
        "explicit",
        "holding",
        "away",
        "low",
        "fallback",
        "unreachable",
        "far",
        "cancel",
    ],
)
def test_return_uses_this_arms_initial_pose_in_one_move(station, monkeypatch, case):
    from scipy.spatial.transform import Rotation

    config, calls, _, poses = station
    prompts = []
    previews = []
    dual = case == "left"
    side = "left" if dual else "right"
    start = Rotation.from_euler("xyz", [2.406, 0.025, 1.575])
    current = Rotation.from_euler("xyz", [3.126, 0.007, 0.033])
    origin = np.array([0.1357, 0.0528, 0.0553])
    with closing(
        ArxStation(config, "dual" if dual else side, "task", allow_motion=True)
    ) as env:

        def set_pose(xyz, rotation):
            wrist = env.wrist_pose(
                side,
                env.coordinates.world_position(np.array(xyz)),
                rotation.as_matrix(),
            )
            poses[side]["state"].update(
                tcp_xyz_m=wrist["xyz"],
                tcp_quaternion_xyzw=wrist["quaternion_xyzw"],
                gripper_position_rad=2.8 if case == "holding" else 5,
            )

        set_pose(origin, start)
        with closing(
            RLToolkit(
                environment="real_dual_arx" if dual else "real_arx",
                runtime_kwargs={
                    "env": env,
                    "confirm_move_fn": lambda msg: (
                        prompts.append(msg) or case != "cancel"
                    ),
                },
            )
        ) as tk:
            set_pose(
                origin
                if case == "away"
                else [0.208, 0.1691, -0.081 if case == "low" else -0.0797],
                current,
            )
            client = env.clients[side]
            original = client.call

            def call(name, **kw):
                if name != "preview_interpolated_pose":
                    return original(name, **kw)
                previews.append(kw)
                if case == "unreachable" or (case == "fallback" and len(previews) == 1):
                    return {"status": "ik_rejected"}
                return {"status": "prepared"}

            monkeypatch.setattr(client, "call", call)
            target = {
                "direct": origin.tolist(),
                "fallback": [0.08, 0.05, 0.06],
                "far": [0.05, 0.25, 0],
            }.get(case, [0.10, 0.05, 0.05])
            explicit = [3.1416, 0, 0.15] if case == "explicit" else None
            out = tk._primitives.move_to(
                xyz=target, arm=side, orientation_rpy=explicit
            ).data
            assert len(previews) == (2 if case == "fallback" else 1)
            if case == "unreachable":
                assert out["error"] == "ik_rejected" and not calls and not prompts
                return
            if case == "cancel":
                assert out["error"] == "operator_cancelled" and not calls
                return
            assert len(calls) == len(prompts) == 1 and calls[0][2] == previews[-1]
            cmd = previews[-1]
            wrist = Rotation.from_quat(cmd["quaternion_xyzw"])
            tool = Rotation.from_matrix(
                env.bases[side][:3, :3] @ wrist.as_matrix() @ env.axes
            )
            center = cmd["xyz"] + wrist.apply(env.offset)
            np.testing.assert_allclose(
                env.bases[side][:3, :3] @ center + env.bases[side][:3, 3],
                env.coordinates.world_position(np.array(target)),
                atol=1e-8,
            )
            if case in {"direct", "near", "left", "fallback"}:
                assert (start.inv() * tool).magnitude() < 1e-8
                assert (
                    "start_orientation_restored" in out["reason"]
                    and out["reason"] in prompts[0]
                )
            else:
                expected = (
                    current
                    if explicit is None
                    else Rotation.from_euler("xyz", explicit)
                )
                assert (expected.inv() * tool).magnitude() < 1e-8
                assert "reason" not in out


@pytest.mark.parametrize(
    "case",
    [
        "aligned",
        "disagreement",
        "missing",
        "sparse",
        "one_side",
        "two_heights",
        "no_prior",
    ],
)
def test_partial_support_requires_independent_depth(case):
    from robots.rl.envs.real_arx import RealArxRLPrimitives
    from robots.rl.perception import CameraCapture

    x, y = np.mgrid[-0.012:0.013:0.002, -0.012:0.013:0.002]
    prior = np.stack([x, y, np.full_like(x, 0.00615)], axis=-1)
    current = prior.copy()
    current[..., 2] = 0.00594
    current[y < -0.0047] = np.nan
    if case == "disagreement":
        prior[..., 2] = 0.018
    if case == "missing":
        current[:] = np.nan
    if case == "sparse":
        current[2:] = np.nan
    if case == "one_side":
        current[y < 0] = np.nan
    if case == "two_heights":
        current[x > 0, 2] += 0.015
    reference = None if case == "no_prior" else CameraCapture(None, None, prior)
    estimate = RealArxRLPrimitives._support_height(current, np.zeros(2), reference)
    if case == "aligned":
        assert estimate == pytest.approx(0.00594)
    else:
        assert estimate is None


@pytest.mark.parametrize("arm", ["right", "dual"])
def test_cropped_circular_rim_center_and_depth(station, arm):
    config, calls, views, _ = station
    camera = views["head"]
    camera["intrinsics"].update(fx=200, fy=200, cx=32, cy=24)
    cfg_path = config.with_name("station.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())
    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[2, 3] = 0.506
    cfg["cameras"]["head"]["parent_from_camera"] = transform.tolist()
    cfg_path.write_text(yaml.safe_dump(cfg))
    row, col = np.indices((48, 64))
    # Centre just outside the right edge. Visible pixels cover about 150 degrees.
    radius = np.hypot(col - 66, row - 24)
    mask = radius <= 22
    _set_depth(camera, np.where(radius >= 20, 0.48, 0.5))
    detection = SimpleNamespace(found=True, mask=mask, box=None)
    sam = SimpleNamespace(segment=lambda *a, **kw: detection)
    with (
        closing(ArxStation(config, arm, "task")) as env,
        closing(
            RLToolkit(
                environment="real_arx" if arm == "right" else "real_dual_arx",
                runtime_kwargs={"env": env, "sam3_client": sam},
            )
        ) as tk,
    ):
        tk.initial_observation()
        seg = ("segment", {"prompt": "blue dish"})
        first = tk.execute_tool(*seg)
        bp = ("back_project", {"mask_id": first.data["mask_id"]})
        for result in [
            first,
            tk.execute_tool(*bp),
            *tk.execute_readonly_batch([seg, bp]),
        ]:
            assert result.data["mask_edges"] == ["right"]
            assert result.data["center_method"] == "circular_rim"
            np.testing.assert_allclose(
                result.data["world_xyz"],
                [8.16, 30 if arm == "right" else 0, -17.4],
                atol=0.12,
            )
        filtered = tk.execute_tool("back_project", {**bp[1], "z_range_cm": [-18, -15]})
        assert "center_method" not in filtered.data
        assert filtered.data["world_xyz"][0] < 7
        prim = tk._primitives
        initial = prim.latest_snapshot.cameras[prim.cameras[0]]
        current = initial.materialize_world().copy()
        xy = np.array([0.082, 0])
        assert prim._support_height(current, xy, initial) is None
        assert prim._rim_support_height(current, xy, initial) == pytest.approx(
            0.006, abs=1e-6
        )
        assert prim._rim_support_height(current, xy - [0.02, 0], initial) is None
        current[..., 2] += 0.009
        assert prim._rim_support_height(current, xy, initial) is None
        current[:] = np.nan
        assert prim._rim_support_height(current, xy, initial) is None
    assert not calls


@pytest.mark.parametrize("case", ["short_arc", "no_bed", "rectangle", "flat"])
def test_unreliable_rim_keeps_visible_median(station, case):
    from robots.rl.envs.real_arx import RealArxRLPrimitives

    config, calls, _, _ = station
    x, y = np.mgrid[-0.10:0.01:0.002, -0.10:0.10:0.002]
    radius = np.maximum(abs(x), abs(y)) if case == "rectangle" else np.hypot(x, y)
    mask = radius <= 0.09
    z = np.where(radius >= 0.085, 0.027, 0.006)
    if case == "short_arc":
        z[abs(y) > 0.05] = 0.006
    elif case == "no_bed":
        mask &= radius > 0.035
    elif case == "flat":
        z[:] = 0.006
    samples = np.stack([x, y, z], axis=-1)[mask]
    with closing(ArxStation(config, "right", "task")) as env:
        prim = RealArxRLPrimitives(env=env, check_cancelled=lambda: None)
        metadata = {}
        points, center = prim._mask_surface_sample(samples, metadata)
        np.testing.assert_allclose(center, np.median(points, axis=0))
        assert "center_method" not in metadata
    assert not calls
