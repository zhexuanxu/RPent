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

"""Continuous-reward pass-through, resume, and binary-success regression tests."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from robots.rl.rollout import (
    InfraEpisodeError,
    _load_completed_episodes,
    build_episode_schedule,
    main,
    run_episode,
)
from robots.rl.server import BINARY_EXECUTE_MEDIA_TYPE, pack_execute_response

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "execute_actions",
            "description": "Execute actions",
            "parameters": {
                "type": "object",
                "properties": {
                    "actions": {"type": "array"},
                    "observe": {"type": "string"},
                },
                "required": ["actions"],
            },
        },
    }
]

# Outcome keys of a binary-success environment, unchanged by reward support.
BINARY_OUTCOME_KEYS = {
    "episode_key",
    "query_id",
    "pass_idx",
    "environment",
    "task",
    "init_state_id",
    "success",
    "truncated",
    "progress_score",
    "turns",
    "num_chains",
    "termination_reason",
    "error_kind",
    "error",
    "compaction_count",
    "num_images",
    "elapsed_s",
}

# Manifest keys written for every episode, with optional score fields absent.
BINARY_MANIFEST_KEYS = {
    "episode_key",
    "query_id",
    "pass_idx",
    "environment",
    "success",
    "turns",
    "num_chains",
    "compaction_count",
    "termination_reason",
    "error_kind",
    "elapsed_s",
    "trajectory_path",
}


def _llm_reply() -> dict[str, Any]:
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "Move.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "execute_actions",
                                "arguments": '{"actions": [{"action": "move_to"}]}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


class _SimLLMEdge:
    """Serve the simulator and LLM HTTP edges while every client path stays real."""

    def __init__(self, environment: str, receipts: list[dict[str, Any]]) -> None:
        self.environment = environment
        self.receipts = receipts
        self.llm_calls = 0
        self.executions = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/sessions/open":
            return self._binary(
                {
                    "session_id": "s1",
                    "environment": self.environment,
                    "system_prompt": "SYS",
                    "user_message": "TASK",
                    "initial_observation": '{"step": 0}',
                    "tools": TOOLS,
                    "image_cameras": [],
                    "init_state_id": 0,
                    "done": False,
                    "success": False,
                    "truncated": False,
                }
            )
        if path == "/v1/chat/completions":
            self.llm_calls += 1
            return httpx.Response(200, json=_llm_reply())
        if path == "/sessions/s1/execute":
            index = min(self.executions, len(self.receipts) - 1)
            self.executions += 1
            return self._binary(self.receipts[index])
        if path == "/sessions/s1/close":
            return httpx.Response(200, json={"ok": True})
        raise AssertionError(f"Unexpected path {path}")

    @staticmethod
    def _binary(meta: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": BINARY_EXECUTE_MEDIA_TYPE},
            content=pack_execute_response(meta, []),
        )


def _rows(*query_ids: str, environment: str = "libero") -> list[dict[str, str]]:
    return [
        {
            "query_id": query_id,
            "answer": json.dumps({"environment": environment, "task_id": i, "seed": i}),
        }
        for i, query_id in enumerate(query_ids)
    ]


def _run_episode(
    tmp_path: Path, edge: _SimLLMEdge, **overrides: Any
) -> tuple[dict[str, Any], str]:
    episode_key = overrides.pop("episode_key", "ep-0")
    episode_dir = tmp_path / "episodes" / episode_key

    async def _run() -> tuple[dict[str, Any], str]:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(edge.handler)
        ) as client:
            return await run_episode(
                model_url="http://mock/v1",
                model_name="deepseek-v4.1-flash",
                sim_url="http://sim",
                task={"environment": edge.environment, "task_id": 0, "seed": 0},
                output_dir=episode_dir,
                episode_key=episode_key,
                query_id=episode_key,
                provider="openai",
                client=client,
                **overrides,
            )

    return asyncio.run(_run())


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    edge: _SimLLMEdge,
    *,
    rows: list[dict[str, str]],
    output_dir: Path | None = None,
    extra_args: tuple[str, ...] = (),
) -> Path:
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(edge.handler)

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _factory)
    resolved_dir = output_dir if output_dir is not None else tmp_path / "run"
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rollout",
            "--model-url",
            "http://mock/v1",
            "--model-name",
            "policy",
            "--provider",
            "openai",
            "--sim-url",
            "http://sim",
            "--tasks-jsonl",
            str(tasks),
            "--output-dir",
            str(resolved_dir),
            *extra_args,
        ],
    )
    main()
    return resolved_dir


def test_run_episode_passes_through_continuous_reward(tmp_path: Path) -> None:
    edge = _SimLLMEdge(
        "robopaint",
        [
            {
                "text": '{"step": 1}',
                "done": False,
                "success": False,
                "truncated": False,
            },
            {
                "text": '{"step": 2}',
                "done": True,
                "success": True,
                "truncated": False,
                "termination_reason": "submit_painting",
                "canvas_sha256": "c" * 64,
                "reward": 0.42,
                "reward_components": {"lab_global": 0.4, "dino_subj": 0.44},
            },
        ],
    )
    outcome, _ = _run_episode(tmp_path, edge)
    assert edge.llm_calls == 2
    assert outcome["success"] is True
    assert outcome["reward"] == 0.42
    assert isinstance(outcome["reward"], float)
    assert outcome["reward_components"] == {"lab_global": 0.4, "dino_subj": 0.44}
    assert outcome["canvas_sha256"] == "c" * 64
    # The receipt's own reason wins over the locally inferred "success".
    assert outcome["termination_reason"] == "submit_painting"

    episode_dir = tmp_path / "episodes" / "ep-0"
    trajectory = json.loads((episode_dir / "trajectory.json").read_text("utf-8"))
    assert trajectory["outcome"]["reward"] == 0.42
    assert trajectory["outcome"]["termination_reason"] == "submit_painting"
    outcome_json = json.loads((episode_dir / "outcome.json").read_text("utf-8"))
    assert outcome_json["reward_components"] == outcome["reward_components"]
    assert outcome_json["canvas_sha256"] == "c" * 64


@pytest.mark.parametrize(
    "reward",
    [True, float("nan"), float("inf"), "0.5"],
    ids=["bool", "nan", "inf", "str"],
)
def test_run_episode_rejects_malformed_reward(tmp_path: Path, reward: Any) -> None:
    edge = _SimLLMEdge(
        "robopaint",
        [
            {
                "text": '{"step": 2}',
                "done": True,
                "success": False,
                "truncated": False,
                "reward": reward,
            }
        ],
    )
    with pytest.raises(InfraEpisodeError) as excinfo:
        _run_episode(tmp_path, edge, save_trajectory=False)
    assert excinfo.value.kind == "tool_protocol"
    assert "finite reward" in str(excinfo.value)
    assert not (tmp_path / "episodes" / "ep-0" / "outcome.json").exists()


def test_binary_success_environment_keeps_existing_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edge = _SimLLMEdge(
        "libero",
        [{"text": '{"step": 10}', "done": True, "success": True, "truncated": False}],
    )
    outcome, _ = _run_episode(tmp_path, edge, save_trajectory=False)
    assert set(outcome) == BINARY_OUTCOME_KEYS
    assert outcome["termination_reason"] == "success"

    output_dir = _run_main(
        monkeypatch,
        tmp_path,
        edge,
        rows=_rows("libero-t0"),
        extra_args=("--no-save-trajectory",),
    )
    manifest = [
        json.loads(line)
        for line in (output_dir / "manifest.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(manifest) == 1
    assert set(manifest[0]) == BINARY_MANIFEST_KEYS
    summary = json.loads((output_dir / "summary.json").read_text("utf-8"))
    assert "rewarded_episodes" not in summary
    assert "mean_reward" not in summary
    assert summary["solved"] == 1
    assert summary["success_rate"] == 1.0


def test_main_writes_reward_into_manifest_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edge = _SimLLMEdge(
        "robopaint",
        [
            {
                "text": '{"step": 2}',
                "done": True,
                "success": True,
                "truncated": False,
                "termination_reason": "submit_painting",
                "canvas_sha256": "d" * 64,
                "reward": 0.6,
                "reward_components": {"lab_global": 0.6},
            }
        ],
    )
    output_dir = _run_main(
        monkeypatch,
        tmp_path,
        edge,
        rows=_rows("paint-t0", environment="robopaint"),
        extra_args=("--no-save-trajectory",),
    )
    record = json.loads((output_dir / "manifest.jsonl").read_text("utf-8").strip())
    assert record["reward"] == 0.6
    assert record["canvas_sha256"] == "d" * 64
    assert record["termination_reason"] == "submit_painting"
    summary = json.loads((output_dir / "summary.json").read_text("utf-8"))
    assert summary["rewarded_episodes"] == 1
    assert summary["mean_reward"] == pytest.approx(0.6)
    assert summary["solved"] == 1
    assert summary["success_rate"] == 1.0
    assert summary["results"][0]["reward"] == 0.6


def test_resume_preserves_continuous_reward_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _rows("resume-t0", "resume-t1", "resume-t2", environment="robopaint")
    schedule = build_episode_schedule(rows)
    output_dir = tmp_path / "resume"
    episodes = output_dir / "episodes"
    for item in schedule:
        (episodes / item["episode_key"]).mkdir(parents=True)
    first = {
        "episode_key": schedule[0]["episode_key"],
        "query_id": schedule[0]["query_id"],
        "pass_idx": 0,
        "environment": "robopaint",
        "success": True,
        "turns": 3,
        "num_chains": 1,
        "compaction_count": 0,
        "termination_reason": "submit_painting",
        "error_kind": None,
        "elapsed_s": 1.0,
        "trajectory_path": None,
        "reward": 0.25,
        "canvas_sha256": "a" * 64,
    }
    second = {
        **first,
        "episode_key": schedule[1]["episode_key"],
        "query_id": schedule[1]["query_id"],
        "success": False,
        "termination_reason": "environment_step_limit",
        "reward": 0.75,
        "canvas_sha256": "b" * 64,
    }
    # An episode that never received a score stays unscored on resume.
    unscored = {
        **first,
        "episode_key": schedule[2]["episode_key"],
        "query_id": schedule[2]["query_id"],
        "success": False,
        "termination_reason": "request_limit",
    }
    unscored.pop("reward")
    unscored.pop("canvas_sha256")
    (output_dir / "manifest.jsonl").write_text(
        json.dumps(first) + "\n", encoding="utf-8"
    )
    (episodes / schedule[0]["episode_key"] / "outcome.json").write_text(
        json.dumps(first), encoding="utf-8"
    )
    # The second episode is recovered from its outcome file alone.
    (episodes / schedule[1]["episode_key"] / "outcome.json").write_text(
        json.dumps(second), encoding="utf-8"
    )
    (episodes / schedule[2]["episode_key"] / "outcome.json").write_text(
        json.dumps(unscored), encoding="utf-8"
    )

    completed = _load_completed_episodes(output_dir, save_trajectory=False)
    assert completed[schedule[0]["episode_key"]]["reward"] == 0.25
    assert completed[schedule[1]["episode_key"]]["reward"] == 0.75
    assert completed[schedule[1]["episode_key"]]["canvas_sha256"] == "b" * 64
    assert "reward" not in completed[schedule[2]["episode_key"]]

    edge = _SimLLMEdge("robopaint", [])
    _run_main(
        monkeypatch,
        tmp_path,
        edge,
        rows=rows,
        output_dir=output_dir,
        extra_args=("--resume", "--no-save-trajectory"),
    )
    assert (edge.llm_calls, edge.executions) == (0, 0)
    summary = json.loads((output_dir / "summary.json").read_text("utf-8"))
    assert summary["episodes_completed"] == 3
    assert summary["episodes_new"] == 0
    assert summary["solved"] == 1
    assert summary["success_rate"] == pytest.approx(1 / 3)
    assert summary["rewarded_episodes"] == 2
    assert summary["mean_reward"] == pytest.approx(0.5)
    assert [record.get("reward") for record in summary["results"]] == [
        0.25,
        0.75,
        None,
    ]
