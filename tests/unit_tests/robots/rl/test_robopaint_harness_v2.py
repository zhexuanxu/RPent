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

"""Verify RoboPaint opening frames and defaults through the Harness v2 pool."""

import asyncio
import base64
import io
import json
import sys
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from robots.rl import server
from robots.rl.envs.robolab import RoboLabRLPrimitives
from robots.rl.geometry import Coordinates, encode_png
from robots.rl.perception import RecordedPerception
from robots.rl.toolkit import RLToolkit
from robots.rl.units import CAMERAS, default_image_size


class _PaintingSimulator:
    def __init__(self):
        self.views = [np.full((720, 960, 3), p, np.uint8) for p in (254, 246)]
        self.reference = encode_png(np.full((725, 1024, 3), 127, np.uint8))
        self.position = [-0.080179, 0.450221, 0.061349]
        self.quaternion = [0, 0, 0, 1]
        self.attempt_actions = 0
        self.episode_ended = False
        self.terminal_result = None
        self.max_steps_per_attempt = 96
        self.last_info = {}
        self.action_message = "Action status=motion_complete."
        self.commands = []

    def get_task_language(self):
        return "Paint the reference."

    def step(self, name, arguments):
        self.commands.append((name, arguments))
        self.attempt_actions += 1
        if name == "SubmitPainting":
            self.episode_ended = True
            self.terminal_result = {
                "reward": 0.37,
                "reward_components": {"lab": 0.37},
                "canvas_sha256": "a" * 64,
                "termination_reason": "submit_painting",
            }
        return self.last_info

    def close(self):
        pass


class _InlineWorker(server._WorkerHandle):
    """Run the worker host without its subprocess and Unix socket."""

    def __init__(self, host):
        self.host = host
        super().__init__(
            0,
            None,
            SimpleNamespace(
                poll=lambda: None, kill=host.shutdown, wait=lambda timeout: 0
            ),
        )

    async def rpc(self, request):
        if request["op"] == "open":
            return self.host.open(request)
        if request["op"] == "close":
            return self.host.close()
        raise AssertionError(f"Unexpected worker request: {request['op']}")


def _worker_host(environment, simulator, monkeypatch, tmp_path):
    host = server._WorkerSessionHost(environment, None, 1.0, None, None, None)
    if environment == "robopaint":
        host.start(scratch_dir=tmp_path)
    monkeypatch.setattr(host, "_build_env", lambda *args, **kwargs: simulator)
    monkeypatch.setattr("rpent.utils.logging._log_initialized", True)
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
    return host


def _batch_properties(opened):
    return next(
        tool["function"]["parameters"]["properties"]
        for tool in opened["tools"]
        if tool["function"]["name"] == "execute_actions"
    )


def test_unrecorded_robopaint_worker_does_not_create_a_framework_log(
    monkeypatch, tmp_path
):
    from logging import FileHandler

    from rpent.utils import logging as run_logging

    host = _worker_host("robopaint", _PaintingSimulator(), monkeypatch, tmp_path)
    monkeypatch.setattr(run_logging, "_log_initialized", False)
    monkeypatch.setattr(run_logging, "_output_dir", None)
    monkeypatch.setattr(
        "robots.rl.pool.worker.tempfile.gettempdir", lambda: str(tmp_path)
    )
    logger = run_logging.get_logger()
    original_handlers = tuple(logger.handlers)
    original_level, original_propagate = logger.level, logger.propagate
    try:
        host.open({"task": {}, "record_artifacts": False})
        response = host.execute({"name": "view_env", "arguments": {"camera": "side"}})
        assert len(response["images"]) == 1
        host.close()
        assert not (tmp_path / "run.log").exists()
        assert not any(
            isinstance(handler, FileHandler) and handler not in original_handlers
            for handler in logger.handlers
        )
    finally:
        host.close()
        for handler in tuple(logger.handlers):
            if handler not in original_handlers:
                logger.removeHandler(handler)
                handler.close()
        logger.setLevel(original_level)
        logger.propagate = original_propagate


@pytest.mark.parametrize("routed", [False, True], ids=["manager", "router"])
@pytest.mark.parametrize(
    "accept",
    [
        server.BINARY_EXECUTE_MEDIA_TYPE,
        "application/octet-stream",
        "application/json",
    ],
    ids=["canonical", "octet-stream", "json"],
)
def test_robopaint_open_preserves_opening_frames(routed, accept, monkeypatch, tmp_path):
    async def run():
        simulator = _PaintingSimulator()
        host = _worker_host("robopaint", simulator, monkeypatch, tmp_path)
        manager = server.SimPoolManager(
            environment="robopaint",
            gpus=[],
            num_workers=1,
            sim_python=sys.executable,
            sam3_endpoint=None,
        )
        worker = _InlineWorker(host)
        manager._workers.add(worker)
        manager._idle.put_nowait(worker)
        manager_app = server.create_app(manager)
        router = server.SimPoolRouter(
            environment="robopaint", backends=["http://manager"]
        )
        try:
            app = manager_app
            if routed:
                router._client = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=manager_app)
                )
                app = server.create_router_app(router)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sim-pool"
            ) as client:
                response = await asyncio.wait_for(
                    client.post(
                        "/sessions/open",
                        json={"task": {}, "output_dir": str(tmp_path)},
                        headers={"Accept": accept},
                    ),
                    timeout=15,
                )
                assert response.status_code == 200, response.text
                if accept == "application/json":
                    assert response.headers["content-type"] == accept
                    opened = response.json()
                    images = [
                        base64.b64decode(frame, validate=True)
                        for frame in opened["images_b64"]
                    ]
                else:
                    assert (
                        response.headers["content-type"]
                        == server.BINARY_EXECUTE_MEDIA_TYPE
                    )
                    opened, images = server.unpack_execute_response(response.content)
                    assert "images_b64" not in opened
                assert default_image_size("robopaint") == 512
                properties = _batch_properties(opened)
                assert properties["actions"]["maxItems"] == 32
                assert properties["observe"]["enum"] == [
                    "none",
                    "all",
                    "overhead",
                    "side",
                ]
                assert opened["image_cameras"] == ["reference", "overhead", "side"]
                summaries = json.loads(opened["initial_observation"])["images"]
                assert [frame["camera"] for frame in summaries] == opened[
                    "image_cameras"
                ]
                assert [frame["size"] for frame in summaries] == [
                    [362, 512],
                    [384, 512],
                    [384, 512],
                ]
                for raw, pixel, size in zip(
                    images,
                    (127, 254, 246),
                    ((512, 362), (512, 384), (512, 384)),
                    strict=True,
                ):
                    with Image.open(io.BytesIO(raw)) as image:
                        assert image.size == size
                        assert image.getpixel((0, 0)) == (pixel,) * 3
                sid = opened["session_id"]
                closed = await client.post(f"/sessions/{sid}/close")
                assert closed.status_code == 200 and closed.json()["closed"], (
                    closed.text
                )
        finally:
            await router.shutdown()
            await manager.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("limit", [3, 17])
def test_robopaint_uses_runtime_batch_limit_and_observe(limit):
    simulator = _PaintingSimulator()
    toolkit = RLToolkit(
        environment="robopaint",
        runtime_kwargs={"env": simulator, "sam3_client": None},
        image_size=480,
        max_actions_per_call=limit,
    )
    try:
        opening = toolkit.initial_observation()
        assert len(opening.images) == 3
        assert opening.data["state"]["step"] == 0
        view = toolkit.execute_tool("view_env", {"camera": "all"})
        assert [image["size"] for image in view.data["images"]] == [[360, 480]] * 2
        assert [image["camera"] for image in view.data["images"]] == [
            "overhead",
            "side",
        ]
        arguments = {"actions": [{"action": "move_to", "xyz": [45.02, 8.02, 6.13]}]}
        invalid = toolkit.execute_tool(
            "execute_actions", {**arguments, "observe": "reference"}
        )
        assert "observe" in invalid.data["error"]
        oversized = toolkit.execute_tool(
            "execute_actions", {"actions": arguments["actions"] * (limit + 1)}
        )
        assert f"Supply 1..{limit} move_to" in oversized.model_text
        assert simulator.commands == []

        for observe, cameras in (
            ("none", []),
            ("side", ["side"]),
            ("all", ["overhead", "side"]),
        ):
            result = toolkit.execute_tool(
                "execute_actions", {**arguments, "observe": observe}
            )
            assert result.data["status"] == "ok", result.data
            assert len(result.images) == len(cameras)
            assert [
                frame["camera"]
                for frame in result.data.get("observation", {}).get("images", [])
            ] == cameras
        assert [name for name, _ in simulator.commands] == ["MoveFlange"] * 3
        waypoint = json.loads(simulator.commands[0][1]["waypointsJson"])["waypoints"][0]
        assert waypoint["position_m"] == pytest.approx([-0.0802, 0.4502, 0.0613])
    finally:
        toolkit.close()


@pytest.mark.parametrize(
    "interruption", [None, "upward-progress", "completed-motion", "lateral-waypoint"]
)
def test_contact_retreat_requires_six_consecutive_stalls_in_model_payload(
    monkeypatch, tmp_path, interruption
):
    simulator = _PaintingSimulator()
    simulator.position = [0.0602, 0.0034, 0.0596]
    simulator.action_message = "Action status=contact_protection. Simulated time=1.0 s."
    host = _worker_host("robopaint", simulator, monkeypatch, tmp_path)
    host.open({"task": {"task_name": "pelican", "seed": 107}})

    def move(z_cm, *, y_cm=-6.02, lateral_waypoint=False):
        actions = [{"action": "move_to", "xyz": [0.34, y_cm, z_cm], "duration_s": 2.0}]
        if lateral_waypoint:
            actions.append(
                {"action": "move_to", "xyz": [2.34, y_cm, z_cm], "duration_s": 2.0}
            )
        packet = host.execute(
            {"name": "execute_actions", "arguments": {"actions": actions}}
        )
        images = packet.pop("images")
        meta, _ = server.unpack_execute_response(
            server.pack_execute_response(packet, images)
        )
        assert "0.339999" not in meta["text"]
        return json.loads(meta["text"])

    try:
        first = move(5.8)
        assert first["state"]["xyz"] == [0.34, -6.02, 5.96]
        assert first["position_unit"] == "cm"
        assert first["status"] == "contact_protection"

        # A sideways slip gives no upward progress. Use the measured XY on later retreats.
        simulator.position = [0.0623, 0.0034, 0.0595]
        for index in range(5):
            retreat = move(7.96, y_cm=-6.02 if index == 0 else -6.23)
            assert retreat["status"] == "contact_protection"
            assert "reason" not in retreat
            assert "at least 2 s" in retreat["feedback"]["protection"]
            assert len(simulator.commands) == index + 2

        if interruption == "upward-progress":
            simulator.position[2] = 0.062
            assert move(17, y_cm=-6.23)["status"] == "contact_protection"
        elif interruption == "completed-motion":
            contact_message = simulator.action_message
            simulator.action_message = "Action status=motion_complete."
            assert move(17, y_cm=-6.23)["status"] == "ok"
            simulator.action_message = contact_message
            assert move(5.8, y_cm=-6.23)["status"] == "contact_protection"
        elif interruption == "lateral-waypoint":
            assert move(17, y_cm=-6.23, lateral_waypoint=True)["status"] == (
                "contact_protection"
            )
        if interruption is not None:
            for _ in range(5):
                assert move(17, y_cm=-6.23)["status"] == "contact_protection"

        count = len(simulator.commands)
        blocked = move(17, y_cm=-6.23)
        assert blocked["status"] == "partial" and blocked["reason"] == "blocked"
        assert len(simulator.commands) == count + 1
        assert move(17, y_cm=-6.23)["reason"] == "blocked"
        assert len(simulator.commands) == count + 1
        assert "submit_painting" in blocked["feedback"]["protection"]
        submitted = host.execute({"name": "submit_painting", "arguments": {}})
        assert submitted["done"] and not submitted["success"]
        assert submitted["reward"] == 0.37
        assert submitted["termination_reason"] == "submit_painting"
        assert "reward" not in json.loads(submitted["text"])
    finally:
        host.close()


@pytest.mark.parametrize(
    "environment,native_hw,display_hw,configured_size",
    [
        ("libero", (1024, 1024), (512, 512), 512),
        ("metaworld", (1024, 1024), (512, 512), 512),
        ("robocasa", (1024, 1024), (512, 512), 512),
        ("robodojo", (480, 640), (384, 512), 512),
        ("robolab", (432, 768), (360, 640), 640),
        ("robotwin", (480, 640), (384, 512), 512),
    ],
)
def test_omitted_open_fields_keep_harness_v2_defaults(
    environment, native_hw, display_hw, configured_size, monkeypatch, tmp_path
):
    class _Primitives(RecordedPerception):
        cameras = CAMERAS[environment]

        def __init__(self, **kwargs):
            self._init_perception(**kwargs)
            self.coordinates = Coordinates(np.zeros(3), np.eye(3))

        def native_success(self):
            return False

        def robot_state(self):
            return {"opening": 0.5}

        def measure(self):
            return SimpleNamespace(state=self.robot_state)

        def capture(self, camera):
            return (
                np.zeros((*native_hw, 3), np.uint8),
                np.zeros((*native_hw, 3), np.float32),
                {},
            )

        def _display_shape(self, native_shape):
            if environment == "robolab":
                return RoboLabRLPrimitives._display_shape(self, native_shape)
            return super()._display_shape(native_shape)

    monkeypatch.setattr("robots.rl.toolkit.primitive_owner", lambda _: _Primitives)
    simulator = SimpleNamespace(
        get_task_language=lambda: "Test task.",
        terminated=False,
        truncated=False,
        close=lambda: None,
    )
    host = _worker_host(environment, simulator, monkeypatch, tmp_path)
    request = server.OpenRequest(task={"seed": 1}, output_dir=str(tmp_path))
    try:
        opened = host.open(request.model_dump())
        props = _batch_properties(opened)
        assert props["actions"]["maxItems"] == 4
        assert props["observe"]["enum"] == ["none", "all", *CAMERAS[environment]]
        assert default_image_size(environment) == configured_size
        assert json.loads(opened["initial_observation"])["images"] == [
            {"camera": camera, "size": list(display_hw)}
            for camera in CAMERAS[environment]
        ]
        assert len(opened["images"]) == len(CAMERAS[environment])
    finally:
        host.close()
