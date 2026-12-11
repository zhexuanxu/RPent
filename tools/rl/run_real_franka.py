#!/usr/bin/env python3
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

"""Zero-shot RL-v2 deployment runner for real single/dual Franka + Robotiq/Franka-Hand.

Connects an OpenAI/SGLang-compatible VLM server (e.g. SGLang serving Qwen3.8-27B
Base / Stage-1 / Stage-2 / Stage-3 checkpoints, with or without ``--tool-call-parser``)
and the SAM3 segmentation service to ``RealFrankaRLPrimitives`` (2x RealSense RGB-D)
or ``RealDualFrankaRLPrimitives`` (3x RealSense RGB-D) via the battle-tested
``robots.{franka,dual_franka}.env_server`` RPC stack, using the exact ``RLToolkit``,
``EpisodeConversation``, system prompt, and centimetre tool schema trained in RL.

Supports:
  - Direct loading of existing ``robots/{franka,dual_franka}/config/*.yaml``
    (e.g. ``rig.yaml``) as well as ``robots/rl/configs/real_franka_*.yaml``;
  - Dual-arm mount-midpoint General Frame (``--mode dual``) AND single-arm
    ``panda_link0`` General Frame on a dual-arm RPC server (``--mode single
    --active-arm right|left``) or native single-arm ``franka.env_server``;
  - Non-moving live RGB-D & first-turn planning verification via ``--observe-only``.
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import yaml

from robots.rl.envs.real_franka_common import (
    RobotiqGeometryConfig,
    SafetyConfig,
    cli_confirm_move,
)
from robots.rl.envs.real_franka_rpc import (
    build_rpc_franka_backend,
    resolve_rl_franka_config,
)
from robots.rl.protocol.conversation import (
    CompactionConfig,
    EpisodeConversation,
)
from robots.rl.sft.llm_client import detect_provider, split_inline_thinking
from robots.rl.sft.rollout import _normalize_tool_calls_for_turn
from robots.rl.toolkit import RLToolkit, openai_tool_schemas, render_prompts
from rpent.utils.logging import get_logger, init_output_dir

logger = get_logger("real_franka_runner")

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNCTION_RE = re.compile(r"\s*<function=([^<>\s]+)>(.*?)</function>\s*", re.DOTALL)
_PARAM_RE = re.compile(r"\s*<parameter=([^<>\s]+)>(.*?)</parameter>", re.DOTALL)


def _coerce_qwen35_arg(value: str, schema: dict[str, Any]) -> Any:
    """Mirror RLinf ``Qwen35ToolCallParser._argument`` without permissive coercion."""
    value = value.removeprefix("\n").removesuffix("\n")
    types = schema.get("type", [])
    if isinstance(types, str):
        types = [types]
    for key in ("anyOf", "oneOf"):
        for branch in schema.get(key, []):
            kind = branch.get("type")
            if isinstance(kind, str):
                types = [*types, kind]
    if "null" in types and value in {"null", "None"}:
        return None
    if not types or "string" in types:
        return value
    if "boolean" in types and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        parsed = json.loads(value)
        json.dumps(parsed, allow_nan=False)
        return parsed
    except ValueError:
        return value


def parse_inline_tool_calls(
    response_text: str | None,
    *,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]], str | None]:
    """Parse raw SGLang ``<tool_call>`` blocks when ``message.tool_calls`` is empty.

    Matches RLinf ``Qwen35ToolCallParser`` (``<function=NAME><parameter=K>V</parameter></function>``)
    byte-for-byte, and also accepts JSON ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``.
    Returns ``(stripped_content, raw_openai_tool_calls, error_tag_or_None)``.
    """
    if not response_text:
        return "", [], None
    matches = list(_TOOL_CALL_RE.finditer(response_text))
    remainder = _TOOL_CALL_RE.sub("", response_text).strip()
    if "<tool_call>" in remainder or "</tool_call>" in remainder:
        return response_text, [], "unclosed_tool_call"
    if not matches:
        return response_text, [], None

    schemas = {
        t["function"]["name"]: t["function"].get("parameters", {})
        for t in (tools or [])
        if isinstance(t, dict)
        and t.get("type") == "function"
        and isinstance(t.get("function"), dict)
    }
    raw_calls: list[dict[str, Any]] = []
    for match in matches:
        inner = match.group(1)
        fn_match = _FUNCTION_RE.fullmatch(inner)
        if fn_match is not None:
            name, body = fn_match.groups()
            props = schemas.get(name, {}).get("properties", {})
            arguments: dict[str, Any] = {}
            pos = 0
            while body[pos:].strip():
                pm = _PARAM_RE.match(body, pos)
                if pm is None:
                    return response_text, [], "malformed_parameter_tag"
                k, v = pm.groups()
                if k in arguments:
                    return response_text, [], "duplicate_parameter"
                arguments[k] = _coerce_qwen35_arg(v, props.get(k, {}))
                pos = pm.end()
            raw_calls.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            )
            continue

        # Fallback: JSON-formatted <tool_call>{"name": ..., "arguments": ...}</tool_call>
        try:
            parsed_json = json.loads(inner.strip())
            if not isinstance(parsed_json, dict) or "name" not in parsed_json:
                return response_text, [], "malformed_function_tag"
            fn_name = str(parsed_json["name"])
            fn_args = parsed_json.get("arguments", {})
            args_str = (
                fn_args
                if isinstance(fn_args, str)
                else json.dumps(fn_args, ensure_ascii=False)
            )
            raw_calls.append(
                {
                    "type": "function",
                    "function": {"name": fn_name, "arguments": args_str},
                }
            )
        except Exception:
            return response_text, [], "malformed_function_tag"

    return remainder, raw_calls, None


class _OperatorMonitor:
    """Non-blocking stdin listener allowing operator completion or abort at any turn."""

    def __init__(self, *, enabled: bool) -> None:
        self._enabled = enabled
        self._events: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self._enabled or not sys.stdin.isatty():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if not line:
                return
            cmd = line.strip().lower()
            if cmd in {"s", "success", "done", "ok"}:
                self._events.put("success")
                return
            if cmd in {"f", "fail", "q", "quit", "stop", "abort"}:
                self._events.put("fail")
                return

    def poll(self) -> str | None:
        try:
            return self._events.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()


class _DryRunMockFrankaEnv:
    """In-memory mock Franka/DualFranka driver matching RPC backend APIs."""

    def __init__(self, *, mode: str, task: str) -> None:
        self._mode = mode
        self._task = task
        self._pose = np.array([0.45, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._left_pose = np.array(
            [0.45, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._right_pose = np.array(
            [0.45, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._grip = 1.0
        self._left_grip = 1.0
        self._right_grip = 1.0
        self.last_info: dict[str, Any] = {"init_state_id": 0}
        self._intrinsic = np.array(
            [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def get_task_language(self) -> str:
        return self._task

    # ---- Single-arm API ----
    def get_tcp_pose(self) -> np.ndarray:
        return self._pose.copy()

    def get_gripper_position(self) -> float:
        return float(self._grip)

    def get_gripper_open(self) -> bool:
        return bool(self._grip >= 0.5)

    def move_to_pose(self, pose_xyzw: np.ndarray) -> None:
        self._pose = np.asarray(pose_xyzw, dtype=np.float64).copy()

    def set_gripper(self, *, open: bool) -> None:
        self._grip = 1.0 if open else 0.0

    def set_gripper_width(self, opening: float) -> None:
        self._grip = float(np.clip(opening, 0.0, 1.0))

    def get_live_camera_observation(
        self, requested_key: str | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        del requested_key
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        depth = np.full((480, 640), 0.65, dtype=np.float32)
        keys = ("third_person", "wrist_1", "base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        return (
            {k: rgb.copy() for k in keys},
            {k: depth.copy() for k in keys},
        )

    def get_camera_metadata(self) -> dict[str, dict[str, Any]]:
        meta = {"intrinsic_K": self._intrinsic.tolist(), "depth_scale": 1.0}
        keys = ("third_person", "wrist_1", "base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        return {k: dict(meta) for k in keys}

    # ---- Dual-arm API ----
    def get_arm_tcp_pose(self, arm: str) -> np.ndarray:
        return (self._left_pose if arm == "left" else self._right_pose).copy()

    def get_arm_gripper_position(self, arm: str) -> float:
        return float(self._left_grip if arm == "left" else self._right_grip)

    def move_arm_pose(self, arm: str, pose_xyzw: np.ndarray) -> None:
        arr = np.asarray(pose_xyzw, dtype=np.float64).copy()
        if arm == "left":
            self._left_pose = arr
        else:
            self._right_pose = arr

    def set_arm_gripper(self, arm: str, *, open: bool) -> None:
        val = 1.0 if open else 0.0
        if arm == "left":
            self._left_grip = val
        else:
            self._right_grip = val

    def set_arm_gripper_width(self, arm: str, opening: float) -> None:
        val = float(np.clip(opening, 0.0, 1.0))
        if arm == "left":
            self._left_grip = val
        else:
            self._right_grip = val

    def get_raw_camera_snapshot(
        self, requested_key: str | None = None
    ) -> dict[str, Any]:
        del requested_key
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        depth = np.full((480, 640), 0.65, dtype=np.float32)
        meta = {"intrinsic_K": self._intrinsic.tolist(), "depth_scale": 1.0}
        keys = (
            "d455",
            "left_wrist",
            "right_wrist",
            "base_0_rgb",
            "left_wrist_0_rgb",
            "right_wrist_0_rgb",
        )
        return {
            "raw_frames": {k: rgb.copy() for k in keys},
            "raw_depths": {k: depth.copy() for k in keys},
            "camera_meta": {k: dict(meta) for k in keys},
        }


def _build_hardware_env(cfg: dict[str, Any], *, task: str, dry_run: bool) -> Any:
    mode = str(cfg.get("mode", "single")).lower()
    if mode not in {"single", "dual"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'single' or 'dual'.")
    if dry_run:
        logger.warning("Running in --dry-run-mock mode (no physical robot motion).")
        return _DryRunMockFrankaEnv(mode=mode, task=task)
    return build_rpc_franka_backend(cfg, task=task)


def _build_sam3_client(endpoint: str | None, timeout_s: float = 30.0) -> Any:
    if not endpoint:
        return None
    from rpent.robots.components.sam3_client import Sam3Client
    from rpent.utils.rpc import make_rpc_client

    return Sam3Client(make_rpc_client(endpoint), timeout_s=timeout_s)


def _call_vlm(
    client: httpx.Client,
    *,
    model_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    parallel_tool_calls: bool = True,
    thinking: bool = True,
    top_k: int = -1,
    provider: str = "auto",
    api_key: str | None = None,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resolved_provider = detect_provider(
        provider,  # type: ignore[arg-type]
        model_name=model_name,
        model_urls=[model_url],
        api_key=api_key,
    )
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "tools": tools,
        "parallel_tool_calls": bool(parallel_tool_calls),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if resolved_provider == "sglang":
        payload["top_k"] = int(top_k)
        payload["chat_template_kwargs"] = {
            "enable_thinking": bool(thinking),
            "preserve_thinking": True,
        }
    resp = client.post(
        f"{model_url.rstrip('/')}/chat/completions",
        headers=headers,
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()


def build_toolkit_from_config(
    cfg: dict[str, Any],
    *,
    task: str,
    dry_run: bool = False,
    confirm_override: bool | None = None,
    output_dir: Path | None = None,
    sam3_client: Any = None,
    env_override: Any = None,
) -> RLToolkit:
    cfg = resolve_rl_franka_config(cfg)
    mode = str(cfg.get("mode", "single")).lower()
    env_name = "real_dual_franka" if mode == "dual" else "real_franka"
    hw_env = (
        env_override
        if env_override is not None
        else _build_hardware_env(cfg, task=task, dry_run=dry_run)
    )
    robotiq_cfg = RobotiqGeometryConfig.from_mapping(cfg.get("robotiq"))
    safety_cfg = SafetyConfig.from_mapping(cfg.get("safety"))
    confirm = (
        safety_cfg.confirm_before_move
        if confirm_override is None
        else bool(confirm_override)
    )
    if confirm != safety_cfg.confirm_before_move:
        safety_cfg = replace(safety_cfg, confirm_before_move=confirm)
    cameras_cfg = cfg.get("cameras", {})
    raw_keys: dict[str, str] = {}
    calibrations: dict[str, str | np.ndarray] = {}
    for cam_name, cam_spec in cameras_cfg.items():
        if isinstance(cam_spec, dict):
            if cam_spec.get("raw_key"):
                raw_keys[cam_name] = str(cam_spec["raw_key"])
            if cam_spec.get("calibration_yaml") and not dry_run:
                calibrations[cam_name] = str(cam_spec["calibration_yaml"])
            elif dry_run:
                calibrations[cam_name] = np.eye(4, dtype=np.float64)

    inf = cfg.get("inference", {})
    sam3 = (
        sam3_client
        if sam3_client is not None
        else (None if dry_run else _build_sam3_client(inf.get("sam3_endpoint")))
    )

    runtime_kwargs: dict[str, Any] = {
        "env": hw_env,
        "sam3_client": sam3,
        "robotiq_cfg": robotiq_cfg,
        "safety_cfg": safety_cfg,
        "camera_raw_keys": raw_keys or None,
        "camera_calibrations": calibrations or None,
        "confirm_move_fn": cli_confirm_move if confirm else None,
    }
    if mode == "dual":
        runtime_kwargs["t_right_from_left"] = cfg["t_right_from_left"]
        runtime_kwargs["table_height_in_right_base_m"] = float(
            cfg.get("table_height_in_right_base_m", 0.0)
        )
    else:
        runtime_kwargs["table_height_above_base_m"] = float(
            cfg.get("table_height_above_base_m", 0.0)
        )

    return RLToolkit(
        runtime_kwargs=runtime_kwargs,
        environment=env_name,
        output_dir=output_dir,
        record_artifacts=output_dir is not None,
        image_size=int(inf.get("image_size", 512)),
        max_actions_per_call=int(inf.get("max_actions_per_call", 4)),
        reasoning=bool(inf.get("thinking", True)),
        include_jaw_mm=bool(inf.get("include_jaw_mm", True)),
    )


def run_real_episode(
    cfg: dict[str, Any],
    *,
    task: str,
    dry_run: bool = False,
    observe_only: bool = False,
    confirm_override: bool | None = None,
    max_turns_override: int | None = None,
    output_dir: Path | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    cfg = resolve_rl_franka_config(cfg)
    inf = cfg.get("inference", {})
    max_turns = int(max_turns_override or inf.get("max_turns", 40))
    max_output_retries = int(inf.get("max_output_retries", 1))
    max_parallel_read_calls = int(inf.get("max_parallel_read_calls", 8))
    thinking_enabled = bool(inf.get("thinking", True))
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    init_output_dir(output_dir, file_log=(output_dir is not None))

    toolkit = build_toolkit_from_config(
        cfg,
        task=task,
        dry_run=dry_run,
        confirm_override=confirm_override,
        output_dir=output_dir,
    )
    hw_env = toolkit._primitives.env
    sys_prompt, usr_msg = render_prompts(
        toolkit.environment,
        reasoning=toolkit.reasoning,
        max_actions_per_call=toolkit.max_actions_per_call,
        max_parallel_read_calls=max_parallel_read_calls,
        include_jaw_mm=toolkit.include_jaw_mm,
    )
    tools = openai_tool_schemas(toolkit.list_tools())
    init_obs = toolkit.initial_observation()
    init_cameras = [str(item["camera"]) for item in init_obs.data.get("images", [])]
    conv = EpisodeConversation(
        system_prompt=sys_prompt,
        user_message=usr_msg,
        initial_observation_text=init_obs.to_text(),
        tools=tools,
        environment=toolkit.environment,
        max_output_retries=max_output_retries,
        max_parallel_read_calls=max_parallel_read_calls,
        initial_images=list(init_obs.images),
        initial_image_cameras=init_cameras,
        compaction=CompactionConfig(
            strategy="dynamic",
            max_tokens=int(inf.get("compaction_max_tokens", 48000)),
            keep_messages=6,
            keep_recent_images=2,
            keep_recent_thinking=2,
        ),
    )

    confirm_active = (
        getattr(toolkit._primitives, "_confirm_move_fn", None) is not None
    )
    max_response_tokens = int(inf.get("max_tokens", 8192))
    monitor = _OperatorMonitor(enabled=(not confirm_active and not observe_only))
    monitor.start()
    print(
        f"[RealFranka] Started {toolkit.environment} | task={task!r} | "
        f"max_turns={max_turns} | max_response_tokens={max_response_tokens} | "
        f"confirm_before_move={confirm_active} | observe_only={observe_only}",
        flush=True,
    )
    print(
        f"[RealFranka] Initial state (cm): {json.dumps(init_obs.data.get('state'))}",
        flush=True,
    )
    if not confirm_active and not observe_only:
        print(
            "[RealFranka] Operator controls: type 's' + Enter (success), "
            "'f' + Enter (fail/stop), or Ctrl+C (abort).",
            flush=True,
        )

    started = time.perf_counter()
    stop_reason = "observe_only" if (observe_only and max_turns <= 0) else "max_turns"
    turns_run = 0
    try:
        with httpx.Client(timeout=600.0, trust_env=False) as client:
            for turn_idx in range(max_turns):
                ev = monitor.poll()
                if ev is not None:
                    toolkit._primitives.mark_operator_complete(
                        success=(ev == "success")
                    )
                    stop_reason = f"operator_{ev}"
                    break
                if toolkit._primitives.ended:
                    stop_reason = (
                        "operator_complete" if toolkit.solved() else "truncated"
                    )
                    break

                turns_run = turn_idx + 1
                conv.maybe_compact()
                messages = conv.wire_messages(inline_base64=True)
                resp = _call_vlm(
                    client,
                    model_url=str(inf["model_url"]),
                    model_name=str(inf["model_name"]),
                    messages=messages,
                    tools=tools,
                    temperature=float(inf.get("temperature", 0.2)),
                    top_p=float(inf.get("top_p", 0.95)),
                    max_tokens=max_response_tokens,
                    parallel_tool_calls=bool(max_parallel_read_calls > 1),
                    thinking=thinking_enabled,
                    top_k=int(inf.get("top_k", -1)),
                    provider=str(inf.get("provider", "auto")),
                    api_key=api_key,
                )
                choice = resp["choices"][0]
                msg = choice["message"]
                finish_reason = choice.get("finish_reason")
                clean_content, reasoning = split_inline_thinking(
                    msg.get("content"), msg.get("reasoning_content")
                )
                raw_content = clean_content or ""
                raw_calls = list(msg.get("tool_calls") or [])
                inline_parse_err: str | None = None
                if not raw_calls and raw_content:
                    raw_content, raw_calls, inline_parse_err = parse_inline_tool_calls(
                        raw_content, tools=tools
                    )
                wire_calls, parsed_calls = _normalize_tool_calls_for_turn(
                    raw_calls, turn_idx
                )
                if reasoning:
                    preview = reasoning.replace("\n", " ")[:220]
                    print(f"[Turn {turns_run} Think] {preview}...", flush=True)

                conv.append_assistant(
                    content=raw_content,
                    reasoning_content=reasoning,
                    tool_calls=wire_calls or None,
                )
                if finish_reason == "length" and not parsed_calls:
                    _, _, _, should_retry = conv.record_protocol_error_or_retry(
                        "response_truncated",
                        "Your response hit max_tokens before emitting a complete tool call. "
                        "Keep thinking concise and emit a valid tool call.",
                    )
                    if should_retry:
                        continue
                    stop_reason = "response_truncated"
                    break

                if not parsed_calls:
                    from robots.rl.protocol.validation import (
                        classify_empty_tool_calls,
                    )

                    if inline_parse_err is not None:
                        err_kind = "tool_call_syntax"
                        err_msg = (
                            f"Malformed <tool_call> syntax ({inline_parse_err}). "
                            "Emit a well-formed tool call."
                        )
                    else:
                        full_raw = str(msg.get("content") or "")
                        missing_think = bool(
                            thinking_enabled
                            and not reasoning
                            and "<think>" in full_raw
                            and "</think>" not in full_raw
                        )
                        err_kind, _, err_msg = classify_empty_tool_calls(
                            raw_content,
                            thinking_enabled=missing_think,
                        )
                    _, _, _, should_retry = conv.record_protocol_error_or_retry(
                        err_kind, err_msg
                    )
                    if should_retry:
                        continue
                    stop_reason = err_kind
                    break

                err_kind, err_msg, args_list, should_retry = (
                    conv.validate_or_retry_batch(parsed_calls)
                )
                if err_kind is not None or args_list is None:
                    print(
                        f"[Turn {turns_run} ProtocolRetry] kind={err_kind} msg={err_msg}",
                        flush=True,
                    )
                    if should_retry:
                        continue
                    stop_reason = err_kind or "tool_arguments"
                    break

                if observe_only and any(
                    c["name"] == "execute_actions" for c in parsed_calls
                ):
                    print(
                        f"[Turn {turns_run} ObserveOnly] Halting before physical motion: "
                        f"{json.dumps(parsed_calls, ensure_ascii=False)}",
                        flush=True,
                    )
                    stop_reason = "observe_only_before_action"
                    break

                if len(parsed_calls) > 1:
                    ev = monitor.poll()
                    if ev is not None:
                        toolkit._primitives.mark_operator_complete(
                            success=(ev == "success")
                        )
                        stop_reason = f"operator_{ev}"
                        break
                    for call, args in zip(parsed_calls, args_list, strict=True):
                        print(
                            f"[Turn {turns_run}] tool={call['name']} args={json.dumps(args)}",
                            flush=True,
                        )
                    batch_results = toolkit.execute_readonly_batch(
                        [
                            (c["name"], a)
                            for c, a in zip(parsed_calls, args_list, strict=True)
                        ]
                    )
                    for call, tool_res in zip(
                        parsed_calls, batch_results, strict=True
                    ):
                        print(
                            f"[Turn {turns_run} Result] {call['name']} -> {tool_res.to_text()[:260]}",
                            flush=True,
                        )
                        conv.append_tool_result(
                            tool_call_id=call["id"],
                            tool_name=call["name"],
                            text=tool_res.to_text(),
                            images=list(tool_res.images),
                        )
                else:
                    call = parsed_calls[0]
                    args = args_list[0]
                    ev = monitor.poll()
                    if ev is not None:
                        toolkit._primitives.mark_operator_complete(
                            success=(ev == "success")
                        )
                        stop_reason = f"operator_{ev}"
                        break
                    print(
                        f"[Turn {turns_run}] tool={call['name']} args={json.dumps(args)}",
                        flush=True,
                    )
                    tool_res = toolkit.execute_tool(call["name"], args)
                    print(
                        f"[Turn {turns_run} Result] {call['name']} -> {tool_res.to_text()[:260]}",
                        flush=True,
                    )
                    conv.append_tool_result(
                        tool_call_id=call["id"],
                        tool_name=call["name"],
                        text=tool_res.to_text(),
                        images=list(tool_res.images),
                    )
                    if toolkit._primitives.ended:
                        stop_reason = (
                            "operator_complete" if toolkit.solved() else "truncated"
                        )
                        break

                if (
                    toolkit._primitives.ended
                    or stop_reason.startswith("operator_")
                    or stop_reason.startswith("observe_only")
                ):
                    break
                if confirm_active and sys.stdin.isatty():
                    op = (
                        input(
                            "[Operator] Enter=continue, 's'=mark success & finish, "
                            "'f'=mark fail & finish: "
                        )
                        .strip()
                        .lower()
                    )
                    if op in {"s", "success"}:
                        toolkit._primitives.mark_operator_complete(success=True)
                        stop_reason = "operator_success"
                        break
                    if op in {"f", "fail", "q", "quit"}:
                        toolkit._primitives.mark_operator_complete(success=False)
                        stop_reason = "operator_fail"
                        break
    except KeyboardInterrupt:
        toolkit._primitives.mark_operator_complete(success=False)
        stop_reason = "keyboard_interrupt"
    finally:
        monitor.stop()
        toolkit.close()
        close_hw = getattr(hw_env, "close", None)
        if callable(close_hw):
            try:
                close_hw()
            except Exception:
                pass

    outcome = {
        "environment": toolkit.environment,
        "model_name": str(inf.get("model_name", "")),
        "task": task,
        "success": bool(toolkit.solved()),
        "stop_reason": stop_reason,
        "turns": turns_run,
        "env_steps": toolkit._primitives.env_steps,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    if output_dir is not None:
        (output_dir / "outcome.json").write_text(
            json.dumps(outcome, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (output_dir / "conversation.json").write_text(
            json.dumps(
                conv.wire_messages(inline_base64=False),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    print(f"[RealFranka] Finished: {json.dumps(outcome)}", flush=True)
    return outcome


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run zero-shot RPent RL-v2 VLM agent on real single/dual Franka."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to RL-v2 Franka YAML or robots/{franka,dual_franka}/config/rig.yaml.",
    )
    parser.add_argument(
        "--task", required=True, help="Natural language task instruction."
    )
    parser.add_argument(
        "--mode",
        choices=["single", "dual"],
        default=None,
        help="Override single-arm vs dual-arm RL schema (e.g. run single-arm on dual rig).",
    )
    parser.add_argument(
        "--active-arm",
        choices=["left", "right"],
        default=None,
        help="Active arm ('left' or 'right') when running --mode single on a dual-arm rig.",
    )
    parser.add_argument(
        "--env-endpoint",
        default=None,
        help="Connect to an already-running Franka/Dual-Franka RPC env_server (e.g. http://127.0.0.1:18081).",
    )
    parser.add_argument(
        "--model-url",
        default=None,
        help="Override VLM OpenAI-compatible /v1 URL (e.g. http://127.0.0.1:30110/v1).",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override served model name (e.g. Qwen3.8-27B-Step60).",
    )
    parser.add_argument(
        "--sam3-endpoint",
        default=None,
        help="Override SAM3 RPC server URL (e.g. http://127.0.0.1:44879).",
    )
    parser.add_argument(
        "--max-parallel-read-calls",
        type=int,
        default=None,
        help="Override parallel segment/back_project limit (1 = single-tool-per-turn, 8 = 3-tier).",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Directory to save RGB-D/step artifacts."
    )
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument(
        "--max-response-tokens",
        "--max-tokens",
        dest="max_tokens",
        type=int,
        default=None,
        help="Override per-turn max response tokens sent to VLM (e.g. 16384 for Base, 8192 for RL ckpt).",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--confirm-before-move",
        dest="confirm",
        action="store_true",
        default=None,
        help="Require interactive operator confirmation before every move_to.",
    )
    parser.add_argument(
        "--no-confirm",
        dest="confirm",
        action="store_false",
        help="Disable interactive move confirmation (autonomous motion).",
    )
    parser.add_argument(
        "--observe-only",
        action="store_true",
        help="Allow read-only observation/segment/back_project turns but stop before physical execute_actions.",
    )
    parser.add_argument(
        "--dry-run-mock",
        action="store_true",
        help="Use mock in-memory Franka env instead of connecting to real hardware.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg_path = Path(args.config).expanduser().resolve()
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = resolve_rl_franka_config(
        raw_cfg,
        config_path=cfg_path,
        mode_override=args.mode,
        active_arm_override=args.active_arm,
        env_endpoint_override=args.env_endpoint,
    )
    inf = cfg.setdefault("inference", {})
    if args.model_url:
        inf["model_url"] = args.model_url
    if args.model_name:
        inf["model_name"] = args.model_name
    if args.sam3_endpoint:
        inf["sam3_endpoint"] = args.sam3_endpoint
    if args.max_parallel_read_calls is not None:
        inf["max_parallel_read_calls"] = int(args.max_parallel_read_calls)
    if args.temperature is not None:
        inf["temperature"] = float(args.temperature)
    if args.max_tokens is not None:
        inf["max_tokens"] = int(args.max_tokens)

    out = Path(args.output_dir) if args.output_dir else None
    run_real_episode(
        cfg,
        task=args.task,
        dry_run=args.dry_run_mock,
        observe_only=args.observe_only,
        confirm_override=args.confirm,
        max_turns_override=args.max_turns,
        output_dir=out,
        api_key=args.api_key,
    )


if __name__ == "__main__":
    main()
