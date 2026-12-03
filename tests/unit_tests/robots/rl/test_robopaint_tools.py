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

"""Regression tests for frozen RoboPaint jobs and service configuration."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from robots.rl.conversation import validate_tool_calls
from robots.rl.toolkit import episode_tools, openai_tool_schemas, render_prompts
from robots.rl.units import argument_hint
from tools.rl import serve
from tools.rl.jobs import prepare_robopaint


@pytest.mark.parametrize("limit", [3, 17])
def test_robopaint_prompt_and_runtime_waypoint_limit(limit):
    prompt, _ = render_prompts(
        "robopaint", max_actions_per_call=limit, max_steps_per_attempt=32
    )
    assert f"up to {limit} ordered" in prompt
    assert "budget of 32 native actions" in prompt
    assert "Use the side view when you need to check the approach height" in prompt
    assert 'observe="overhead"' in prompt
    assert "2 cm" in prompt
    for stale in (
        "grasp TCP",
        "release gripper",
        "back_project",
        "observation_id",
        "write_note",
        "0.02 m",
    ):
        assert stale not in prompt

    tools = openai_tool_schemas(episode_tools(None, "robopaint", max_actions=limit))
    functions = {tool["function"]["name"]: tool["function"] for tool in tools}
    assert list(functions) == ["view_env", "execute_actions", "submit_painting"]
    batch = functions["execute_actions"]
    assert batch["parameters"]["properties"]["actions"]["maxItems"] == limit
    for text in (
        "Validate the entire list",
        "strictly in list order",
        "contact protection",
        "post-batch observation",
        "view_env",
    ):
        assert text in batch["description"]

    schemas = {name: tool["parameters"] for name, tool in functions.items()}
    waypoint = {"action": "move_to", "xyz": [45, 0, 20], "duration_s": 1.0}
    (error, hint, _) = validate_tool_calls(
        [
            {
                "name": "execute_actions",
                "arguments": {"actions": [waypoint] * (limit + 1)},
            }
        ],
        schemas,
        "robopaint",
    )
    assert error == "tool_arguments"
    assert f"Supply 1..{limit} move_to waypoints" in hint
    assert "1..32" not in hint
    assert f"1..{limit}" in argument_hint(
        "execute_actions", "robopaint", max_actions_per_call=limit
    )
    assert validate_tool_calls(
        [{"name": "execute_actions", "arguments": {"actions": [waypoint]}}],
        schemas,
        "robopaint",
    ) == (None, None, {"actions": [waypoint]})


def test_robopaint_manifest_freezes_single_relative_reference(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    reference = root / "stage1/stroke.png"
    reference.parent.mkdir(parents=True)
    Image.new("RGB", (1024, 725), (23, 46, 89)).save(reference)
    output_dir = tmp_path / "manifests"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_robopaint.py",
            "--dataset-root",
            str(root),
            "--reference",
            "stage1/stroke.png",
            "--dataset-version",
            "smoke-v1",
            "--output-dir",
            str(output_dir),
        ],
    )
    prepare_robopaint.main()
    prepare_robopaint.main()

    manifest = output_dir / "robopaint-smoke.jsonl"
    frozen = manifest.read_bytes()
    row = json.loads(frozen)
    assert row == {
        "environment": "robopaint",
        "task_name": "robopaint_smoke",
        "goal": "Reproduce the reference painting.",
        "seed": 107,
        "dataset_version": "smoke-v1",
        "reference_image": "stage1/stroke.png",
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "max_steps_per_attempt": 32,
    }

    Image.new("RGB", (1024, 725), (89, 46, 23)).save(reference)
    with pytest.raises(SystemExit) as error:
        prepare_robopaint.main()
    assert error.value.code == 2
    assert manifest.read_bytes() == frozen


def test_robopaint_service_configures_xorg_slots_and_disables_shared_sam3(
    tmp_path, monkeypatch
):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    player = runtime / "AgentArk.x86_64"
    player.touch()
    log_dir = tmp_path / "logs"
    config_path = tmp_path / "services.yaml"
    config_path.write_text(
        f"""
log_dir: {log_dir}
sam3_endpoint: http://127.0.0.1:28510
robopaint_reward:
  python: /reward/bin/python
  port: 28565
  gpu: 7
  dino_model: /reward/dino
  siglip_model: /reward/siglip
  local_files_only: true
simulators:
  robopaint:
    python: /paint/bin/python
    port: 28563
    gpus: [4, 6]
    displays: {{4: ":104", 6: ":106"}}
    workers: 2
    sleepable: true
    assets_path: {runtime}
    sam3_endpoint: null
    port_base: 29000
    port_stride: 16
    reward_timeout_s: 2.5
    env:
      ROBOPAINT_DATASET_ROOT: /paint/dataset
  libero:
    port: 28564
    workers: 1
    gpus: [5]
"""
    )
    launched = {}

    def spawn(name, cmd, launch_log_dir, env):
        launched[name] = (cmd, env)
        assert launch_log_dir == log_dir
        return SimpleNamespace(poll=lambda: None)

    def stop_after_readiness(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, "argv", ["serve.py", "--config", str(config_path)])
    monkeypatch.setattr(serve, "_spawn", spawn)
    monkeypatch.setattr(serve, "_wait_http_health", lambda *args, **kwargs: {})
    monkeypatch.setattr(serve, "_raise_nofile_limit", lambda: None)
    monkeypatch.setattr(
        serve,
        "signal",
        SimpleNamespace(
            SIGINT=2,
            SIGTERM=15,
            signal=lambda *args: None,
        ),
    )
    monkeypatch.setattr(
        serve,
        "time",
        SimpleNamespace(sleep=stop_after_readiness, monotonic=lambda: 0.0),
    )
    with pytest.raises(KeyboardInterrupt):
        serve.main()

    command, env = launched["pool_robopaint"]
    assert command[0] == "/paint/bin/python"
    assert command[command.index("--sim-python") + 1] == "/paint/bin/python"
    assert command[command.index("--gpus") + 1 : command.index("--gpus") + 3] == [
        "4",
        "6",
    ]
    assert "--sleepable" in command
    assert "--sam3-endpoint" not in command
    assert json.loads(env["ROBOPAINT_GPU_DISPLAYS"]) == {"4": ":104", "6": ":106"}
    assert env["AGENTARK_ENV_PATH"] == str(player)
    assert env["ROBOPAINT_DATASET_ROOT"] == "/paint/dataset"
    assert command[command.index("--port-base") + 1] == "29000"
    assert command[command.index("--port-stride") + 1] == "16"
    assert command[command.index("--reward-endpoint") + 1] == "http://127.0.0.1:28565"
    assert command[command.index("--reward-timeout-s") + 1] == "2.5"

    reward, reward_env = launched["robopaint_reward"]
    assert reward[:3] == ["/reward/bin/python", "-m", "robots.rl.reward.server"]
    assert reward[reward.index("--device") + 1] == "cuda:0"
    assert reward[reward.index("--dino-model") + 1] == "/reward/dino"
    assert reward[reward.index("--siglip-model") + 1] == "/reward/siglip"
    assert "--local-files-only" in reward
    assert reward_env["CUDA_VISIBLE_DEVICES"] == "7"

    libero, libero_env = launched["pool_libero"]
    assert libero[libero.index("--sam3-endpoint") + 1] == "http://127.0.0.1:28510"
    assert "AGENTARK_ENV_PATH" not in libero_env


def test_robopaint_xorg_display_base_uses_physical_gpu_ordinals():
    env = {}
    serve._configure_robopaint({"gpus": [4, 6], "display_base": 100}, env)
    assert json.loads(env["ROBOPAINT_GPU_DISPLAYS"]) == {"4": ":104", "6": ":106"}
