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

"""Focused regression tests for EGL 0x8cdd render fault isolation and router failover."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi import HTTPException

from robots.rl.pool.manager import SimPoolManager, _WorkerHandle
from robots.rl.pool.router import SimPoolRouter
from robots.rl.pool.vram import (
    SimPoolRenderError,
    _is_retryable_open_http_error,
    is_render_init_error,
)

_EGL_ERR = "FatalError: Offscreen framebuffer is not complete, error 0x8cdd"


class _FakeProc:
    """Signal-safe stub process (pid=None prevents accidental os.killpg calls)."""

    pid = None

    def __init__(self) -> None:
        self._rc: int | None = None

    def poll(self) -> int | None:
        return self._rc

    def terminate(self) -> None:
        self._rc = -15

    def kill(self) -> None:
        self._rc = -9

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        self._rc = 0 if self._rc is None else self._rc
        return self._rc


def _make_worker(wid: int, gpu: int, rpc_fn, *, slots: int = 1) -> _WorkerHandle:
    w = _WorkerHandle(worker_id=wid, gpu=gpu, proc=_FakeProc(), slots_capacity=slots)
    w.rpc = rpc_fn
    return w


def _make_manager(**kwargs: Any) -> SimPoolManager:
    kwargs.setdefault("sim_python", "python")
    kwargs.setdefault("sam3_endpoint", "http://127.0.0.1:28520")
    return SimPoolManager(**kwargs)


def test_render_error_classification() -> None:
    assert is_render_init_error(_EGL_ERR)
    assert is_render_init_error(SimPoolRenderError("egl"))
    assert _is_retryable_open_http_error(500, _EGL_ERR)
    assert _is_retryable_open_http_error(503, "SimPoolRenderError")
    assert not _is_retryable_open_http_error(400, "invalid task")


def test_manager_recycles_0x8cdd_quarantines_gpu_and_blocks_stale_clear() -> None:
    async def _run() -> None:
        mgr = _make_manager(
            environment="libero",
            gpus=[0, 1],
            num_workers=2,
            open_render_retries=1,
            gpu_render_quarantine_threshold=2,
            gpu_render_quarantine_base_s=30.0,
        )
        retired: list[int] = []
        spawned: list[int] = []

        async def _fake_retire(h: _WorkerHandle) -> None:
            h.replaced = True
            h.alive = False
            mgr._workers.discard(h)
            retired.append(h.worker_id)

        async def _fake_spawn(gpu: int | None, **_kw: Any) -> _WorkerHandle:
            spawned.append(-1 if gpu is None else gpu)
            w = _make_worker(100 + len(spawned), 0 if gpu is None else gpu, _ok_rpc)
            mgr._workers.add(w)
            mgr._idle.put_nowait(w)
            return w

        async def _bad_rpc(_payload: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError(_EGL_ERR)

        async def _ok_rpc(_payload: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True}

        mgr._retire_worker = _fake_retire  # type: ignore[method-assign]
        mgr._spawn_worker = _fake_spawn  # type: ignore[method-assign]

        w_bad = _make_worker(1, 0, _bad_rpc)
        w_ok = _make_worker(2, 1, _ok_rpc)
        for w in (w_bad, w_ok):
            mgr._workers.add(w)
            mgr._idle.put_nowait(w)

        # Single-slot 0x8cdd retires bad worker (never returned to idle) and succeeds on GPU 1.
        res = await mgr.open_session({"task": {"task": "t1"}})
        await asyncio.sleep(0)
        assert res["ok"] is True
        assert 1 in retired
        assert w_bad not in mgr._workers

        # Second failure on GPU 0 triggers quarantine; stale pre-quarantine gen cannot clear it.
        old_gen = mgr._gpu_render_gen.get(0, 0)
        mgr._record_gpu_render_failure(0, RuntimeError(_EGL_ERR))
        assert mgr._is_gpu_render_quarantined(0)
        mgr._record_gpu_render_success(0, old_gen)
        assert mgr._is_gpu_render_quarantined(0)

        # Current-gen recovery probe clears quarantine without exceeding num_workers.
        cur_gen = mgr._gpu_render_gen[0]
        mgr._record_gpu_render_success(0, cur_gen)
        await asyncio.sleep(0)
        assert not mgr._is_gpu_render_quarantined(0)
        assert len(mgr._workers) <= mgr.num_workers

    asyncio.run(_run())


def test_manager_execute_render_error_does_not_replay_and_keeps_siblings() -> None:
    async def _run() -> None:
        mgr = _make_manager(
            environment="robolab", gpus=[0], num_workers=1, slots_per_worker=2
        )
        calls = 0

        async def _rpc(_payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            raise RuntimeError(_EGL_ERR)

        w = _make_worker(1, 0, _rpc, slots=2)
        w.active_sessions.update({"s-fail", "s-sibling"})
        mgr._workers.add(w)
        mgr._sessions["s-fail"] = w
        mgr._sessions["s-sibling"] = w

        with pytest.raises(SimPoolRenderError):
            await mgr.execute("s-fail", "move", {})
        assert calls == 1
        assert "s-fail" not in mgr._sessions
        assert "s-sibling" in mgr._sessions
        assert w.needs_recycle is True
        assert not w.replaced

    asyncio.run(_run())


def test_spawn_strips_inherited_mujoco_egl_device_id() -> None:
    captured_env: dict[str, str] = {}

    def _fake_popen(_cmd: Any, **kwargs: Any) -> _FakeProc:
        captured_env.update(kwargs["env"])
        raise RuntimeError("stop-after-env-capture")

    async def _run() -> None:
        mgr = _make_manager(environment="libero", gpus=[3], num_workers=1)
        with (
            patch.dict(os.environ, {"MUJOCO_EGL_DEVICE_ID": "0"}, clear=False),
            patch("robots.rl.pool.manager.subprocess.Popen", side_effect=_fake_popen),
            pytest.raises(RuntimeError, match="stop-after-env-capture"),
        ):
            await mgr._spawn_worker_impl(3)

    asyncio.run(_run())
    assert "MUJOCO_EGL_DEVICE_ID" not in captured_env


def test_router_failover_single_probe_stale_guard_and_budget() -> None:
    async def _run() -> None:
        hits: dict[str, int] = {"bad": 0, "good": 0}
        bad_recovers = False
        probe_gate = asyncio.Event()
        probe_entered = asyncio.Event()

        class _Transport(httpx.AsyncBaseTransport):
            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                host = request.url.host
                assert host is not None
                if request.url.path == "/health":
                    return httpx.Response(200, json={"ok": True, "workers_target": 4})
                hits[host] += 1
                if host == "bad":
                    if bad_recovers:
                        probe_entered.set()
                        await probe_gate.wait()
                        return httpx.Response(
                            200, json={"session_id": f"bad-{hits[host]}"}
                        )
                    return httpx.Response(500, text=_EGL_ERR)
                return httpx.Response(200, json={"session_id": f"good-{hits[host]}"})

        router = SimPoolRouter(
            environment="libero",
            backends=["http://bad:28561", "http://good:28561"],
            failover_cooldown_s=10.0,
            max_failover_attempts=1,
        )
        router._client = httpx.AsyncClient(transport=_Transport())
        try:
            await router.health()
            # 1) 0x8cdd HTTP 500 fails over to good and cools down bad.
            res = await router.open_session({"task": {}})
            assert res["session_id"].startswith("good-")
            assert router._consec_failures["http://bad:28561"] == 1
            assert router._cooldown_until["http://bad:28561"] > time.monotonic()

            # 2) While cooling, subsequent opens route strictly to good.
            for _ in range(3):
                r = await router.open_session({"task": {}})
                assert r["session_id"].startswith("good-")
            assert hits["bad"] == 1

            # 3) After cooldown expires, exactly ONE half-open probe hits bad while
            #    concurrent opens go to good (no stampede and no permanent starvation).
            bad_recovers = True
            router._cooldown_until["http://bad:28561"] = time.monotonic() - 1.0
            t_probe = asyncio.create_task(router.open_session({"task": {}}))
            await asyncio.wait_for(probe_entered.wait(), timeout=2.0)
            concurrent = await asyncio.gather(
                *(router.open_session({"task": {}}) for _ in range(4))
            )
            assert all(r["session_id"].startswith("good-") for r in concurrent)
            assert hits["bad"] == 2
            probe_gate.set()
            probed = await t_probe
            assert probed["session_id"].startswith("bad-")
            assert router._consec_failures["http://bad:28561"] == 0
        finally:
            await router.shutdown()

    asyncio.run(_run())


def test_router_stale_success_and_cohort_busy_budget() -> None:
    async def _run() -> None:
        hits = {"bad": 0, "busy": 0}
        stale_gate = asyncio.Event()
        stale_entered = asyncio.Event()

        class _Transport(httpx.AsyncBaseTransport):
            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                host = request.url.host
                assert host is not None
                if request.url.path == "/health":
                    return httpx.Response(200, json={"ok": True, "workers_target": 2})
                hits[host] += 1
                if host == "bad":
                    if hits["bad"] == 1:
                        stale_entered.set()
                        await stale_gate.wait()
                        return httpx.Response(200, json={"session_id": "stale-ok"})
                    return httpx.Response(503, text=_EGL_ERR)
                if hits["busy"] == 1:
                    return httpx.Response(503, text="cohort busy: no idle worker")
                return httpx.Response(200, json={"session_id": "busy-ok"})

        router = SimPoolRouter(
            environment="robolab",
            backends=["http://bad:28564", "http://busy:28564"],
            failover_cooldown_s=30.0,
            cohort_retry_sleep_s=0.01,
            max_failover_attempts=1,
        )
        router._client = httpx.AsyncClient(transport=_Transport())
        try:
            await router.health()
            # Stale open started before a newer cooldown must NOT clear the newer cooldown.
            t_stale = asyncio.create_task(router.open_session({"task": {}}))
            await asyncio.wait_for(stale_entered.wait(), timeout=2.0)
            router._reserved["http://busy:28564"] = 2
            res = await router.open_session({"task": {}})
            assert res["session_id"] == "busy-ok"
            # Cohort-busy retry must NOT re-hit the already-failed backend.
            assert hits["bad"] == 2
            cd_before = router._cooldown_until["http://bad:28564"]
            assert cd_before > time.monotonic()
            stale_gate.set()
            assert (await t_stale)["session_id"] == "stale-ok"
            assert router._cooldown_until["http://bad:28564"] == cd_before

            # When all backends are cooling/probing, concurrent opens never stampede probes.
            router._cooldown_until["http://busy:28564"] = time.monotonic() + 30.0
            router._consec_failures["http://busy:28564"] = 1
            router._probing.add("http://bad:28564")
            with pytest.raises(HTTPException) as exc_info:
                await router.open_session({"task": {}})
            assert exc_info.value.status_code == 503
        finally:
            await router.shutdown()

    asyncio.run(_run())
