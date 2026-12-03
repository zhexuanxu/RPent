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

"""Exercise RoboPaint cancellation and retry classification at the pool boundary."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest

from robots.rl import server
from robots.rl.pool.worker import WorkerInfrastructureError
from robots.rl.protocol.sim_client import SimPoolClient, SimPoolClientError


def _pool(
    workers: int = 1, *, reward_endpoint: str | None = "http://reward"
) -> server.SimPoolManager:
    return server.SimPoolManager(
        environment="robopaint",
        gpus=[],
        num_workers=workers,
        sim_python=sys.executable,
        sam3_endpoint=None,
        sleepable=True,
        reward_endpoint=reward_endpoint,
    )


@pytest.mark.parametrize(
    "endpoint", [None, "", "file:///tmp/reward", "http://host:0", "http://host?stage=1"]
)
def test_robopaint_pool_fails_before_spawning_without_valid_reward_endpoint(
    endpoint,
) -> None:
    async def scenario() -> None:
        manager = _pool(reward_endpoint=endpoint)
        try:
            with pytest.raises(ValueError, match="--reward-endpoint"):
                await manager.start()
            assert not manager._sock_path.exists()
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "mode, flag, value",
    [("serve", "--port", "28566"), ("worker", "--socket", "/tmp/no-pool.sock")],
)
def test_robopaint_cli_requires_reward_endpoint(
    mode, flag, value, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["server", mode, "--env", "robopaint", flag, value]
    )
    with pytest.raises(SystemExit) as caught:
        server.main()
    assert caught.value.code == 2
    assert "RoboPaint requires --reward-endpoint" in capsys.readouterr().err


@pytest.mark.parametrize("retryable", [False, True])
@pytest.mark.parametrize("operation", ["open", "execute"])
def test_robopaint_error_classification_survives_router(operation, retryable) -> None:
    async def scenario() -> None:
        manager = _pool()
        # The worker is a live inline RPC fixture, with no OS process to terminate.
        process = SimpleNamespace(
            poll=lambda: None, kill=lambda: None, wait=lambda timeout: 0
        )
        worker = server._WorkerHandle(0, None, process)
        calls = []

        async def rpc(request):
            op = request["op"]
            if op == "close":
                return {"closed": True}
            calls.append(op)
            if op == operation:
                raise WorkerInfrastructureError(
                    {
                        "kind": "robo_test",
                        "message": "RoboPaint fixture fault",
                        "retryable": retryable,
                        "dataset_version": "fixture-v1",
                    }
                )
            assert op == "open"
            return {
                "environment": "robopaint",
                "images": [b"reference"],
                "done": False,
            }

        worker.rpc = rpc
        manager._workers.add(worker)
        manager._idle.put_nowait(worker)

        async def retire(handle):
            await asyncio.shield(manager._retire_worker(handle))

        manager._replace_worker = retire
        router = server.SimPoolRouter(environment="robopaint", backends=["http://pool"])
        router._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.create_app(manager))
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.create_router_app(router))
            ) as http:
                client = SimPoolClient(http)
                task = {"environment": "robopaint"}
                if operation == "open":
                    # A deterministic error must stop before any fallback seed.
                    if not retryable:
                        task.update(seed=1, fallback_seeds=[2])
                    with pytest.raises(SimPoolClientError) as caught:
                        await client.open_session("http://router", task)
                    assert calls == ["open"]
                else:
                    opened, images = await client.open_session("http://router", task)
                    assert images == [b"reference"]
                    sid = opened["session_id"]
                    with pytest.raises(SimPoolClientError) as caught:
                        await client.execute(
                            "http://router", sid, "submit_painting", {}
                        )
                    await client.close_session("http://router", sid)
                    assert calls == ["open", "execute"]
                assert caught.value.retryable is retryable
                assert caught.value.kind == "robo_test"
                assert caught.value.detail["dataset_version"] == "fixture-v1"
                assert "RoboPaint fixture fault" in str(caught.value)
        finally:
            await router.shutdown()
            await manager.shutdown()

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


@pytest.mark.parametrize("environment", ["robopaint", "libero"])
def test_capacity_503_serializes_retryability_for_robopaint_only(environment) -> None:
    async def scenario() -> None:
        manager = server.SimPoolManager(
            environment=environment,
            gpus=[0],
            num_workers=1,
            sim_python=sys.executable,
            sam3_endpoint=None,
            min_free_vram_gb=8.0,
            open_vram_wait_timeout_s=0.0,
            vram_provider=lambda: {0: 0.0},
        )
        process = SimpleNamespace(
            poll=lambda: None, kill=lambda: None, wait=lambda timeout: 0
        )
        worker = server._WorkerHandle(0, 0, process)
        manager._workers.add(worker)
        manager._idle.put_nowait(worker)
        router = server.SimPoolRouter(environment=environment, backends=["http://pool"])
        router._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.create_app(manager))
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.create_router_app(router)),
                base_url="http://router",
            ) as client:
                response = await client.post("/sessions/open", json={"task": {}})
                assert response.status_code == 503
                detail = response.json()["detail"]
                if environment == "robopaint":
                    assert detail["kind"] == "sim_pool_capacity"
                    assert detail["retryable"] is True
                    assert "8.0 GiB" in detail["message"]
                else:
                    assert "8.0 GiB" in json.loads(detail)["detail"]
                assert manager.health()["active_sessions"] == 0
        finally:
            await router.shutdown()
            await manager.shutdown()

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


def test_sleep_cancels_active_score_and_waits_for_worker_cleanup(monkeypatch) -> None:
    async def scenario() -> None:
        manager = _pool()
        worker = server._WorkerHandle(0, None, slot=manager._free_slots.pop())
        manager._workers.add(worker)
        manager._sessions["painting"] = worker
        execute_started = asyncio.Event()
        release_score = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = threading.Event()
        loop = asyncio.get_running_loop()
        cleanup_threads = []

        async def held_score(payload):
            assert payload["op"] == "execute"
            execute_started.set()
            await release_score.wait()
            return {"done": True, "reward": 0.95}

        def cleanup(handle):
            assert handle is worker
            cleanup_threads.append(threading.get_ident())
            loop.call_soon_threadsafe(cleanup_started.set)
            assert release_cleanup.wait(2)

        worker.rpc = held_score
        monkeypatch.setattr(manager, "_cleanup_worker_process", cleanup)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.create_app(manager)),
                base_url="http://pool",
            ) as client:
                executing = asyncio.create_task(
                    client.post(
                        "/sessions/painting/execute", json={"name": "submit_painting"}
                    )
                )
                await execute_started.wait()
                sleeping = asyncio.create_task(client.post("/pool/sleep"))
                await cleanup_started.wait()
                try:
                    assert not sleeping.done()
                    assert manager._retire_worker(worker) is manager._retire_worker(
                        worker
                    )
                    health = (await client.get("/health")).raise_for_status().json()
                    assert health["sleeping"] and health["active_sessions"] == 0
                    assert not manager._free_slots
                    release_score.set()
                    cancelled = await executing
                    assert cancelled.status_code == 499
                    assert "reward" not in cancelled.json()
                finally:
                    release_cleanup.set()
                slept = (await sleeping).raise_for_status().json()
                assert slept["workers_total"] == 0
                assert len(cleanup_threads) == 1
                assert cleanup_threads[0] != threading.get_ident()
                assert manager._free_slots == {0}
        finally:
            release_cleanup.set()
            await manager.shutdown()

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


def test_failed_spawn_releases_only_its_slot_before_wake(monkeypatch) -> None:
    async def scenario() -> None:
        manager = _pool()
        commands = []
        cleaned = []

        def cleanup(handle):
            cleaned.append(handle.slot)

        def spawn(cmd, **kwargs):
            commands.append(cmd)
            if len(commands) == 1:
                raise OSError("synthetic spawn failure")
            worker_id = int(cmd[cmd.index("--worker-id") + 1])
            manager._ready_waiters.pop(worker_id).set_result(
                (asyncio.StreamReader(), SimpleNamespace(close=lambda: None))
            )
            return SimpleNamespace(poll=lambda: 0)

        monkeypatch.setattr(manager, "_cleanup_worker_process", cleanup)
        monkeypatch.setattr("robots.rl.pool.manager.subprocess.Popen", spawn)
        try:
            with pytest.raises(OSError, match="synthetic spawn failure"):
                await manager._spawn_worker(None, max_attempts=1)
            assert cleaned == [0]
            assert manager._free_slots == {0}
            ready = await manager.wake()
            assert ready["workers_idle"] == 1
            assert [cmd[cmd.index("--port-slot") + 1] for cmd in commands] == ["0", "0"]
            assert not manager._free_slots
        finally:
            await manager.shutdown()
        assert cleaned == [0, 0]
        assert manager._free_slots == {0}

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


def test_robopaint_execute_transport_error_is_retryable_without_replay() -> None:
    calls = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/sessions/open":
            return httpx.Response(200, json={"session_id": "painting"})
        if request.url.path == "/sessions/painting/close":
            return httpx.Response(200, json={"closed": True})
        raise httpx.ReadError("Physical action response was lost", request=request)

    async def scenario() -> None:
        router = server.SimPoolRouter(environment="robopaint", backends=["http://pool"])
        router._client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.create_router_app(router))
            ) as http:
                client = SimPoolClient(http)
                opened, _ = await client.open_session("http://router", {})
                with pytest.raises(SimPoolClientError) as caught:
                    await client.execute(
                        "http://router", opened["session_id"], "submit_painting", {}
                    )
                assert caught.value.retryable is True
                await client.close_session("http://router", opened["session_id"])
                assert calls == [
                    "/sessions/open",
                    "/sessions/painting/execute",
                    "/sessions/painting/close",
                ]
        finally:
            await router.shutdown()

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))
