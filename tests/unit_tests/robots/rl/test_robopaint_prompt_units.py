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

"""Contract tests for the RoboPaint worktable prompt in centimetres."""

from __future__ import annotations

import re
from pathlib import Path

from robots.rl import toolkit
from robots.rl.envs.robopaint import TABLE_HEIGHT_ABOVE_BASE_M, brush_coordinates
from robots.rl.units import CENTIMETERS

# The translator rewrites "<number> m" into centimetres; anything it leaves behind
# would reach the model as a metre value inside a centimetre payload.
_UNTRANSLATED_METRE = re.compile(
    r"(?<![\w.])([+-]?(?:\d+\.?\d*|\.\d+))\s*(?:metres?|meters?|m)(?=/s|\b)"
)
_LONG_DECIMAL_TAIL = re.compile(r"\d+\.\d{6,}")


def prompt(*, max_actions_per_call: int = 16, max_steps_per_attempt: int = 32) -> str:
    """Return the rendered RoboPaint system prompt."""
    system, _ = toolkit.render_prompts(
        "robopaint",
        max_actions_per_call=max_actions_per_call,
        max_steps_per_attempt=max_steps_per_attempt,
    )
    return system


def test_prompt_publishes_no_untranslated_metre_values():
    source = Path(toolkit.__file__).with_name("prompts") / "robopaint_general.md"
    assert "Example:" not in source.read_text(encoding="utf-8")
    text = prompt()
    assert _UNTRANSLATED_METRE.search(text) is None, _UNTRANSLATED_METRE.search(text)
    assert _LONG_DECIMAL_TAIL.search(text) is None


def test_prompt_publishes_worktable_geometry_and_the_ten_bowls():
    text = prompt()
    expected = (
        # canvas bounds, size, centre and quarter anchors
        "X from 29.7 cm to 63.7 cm and Y from -33.1 cm to 14.9 cm",
        "34 cm deep along X and 48 cm wide along Y",
        "centred at X=46.7 cm and Y=-9.1 cm",
        "X is 63.7 cm, 55.2 cm, 46.7 cm, 38.2 cm, 29.7 cm",
        "Y is 14.9 cm, 2.9 cm, -9.1 cm, -21.1 cm, -33.1 cm",
        "Row 0 is the far edge at the maximum X",
        "Column 0 is the left edge at the maximum Y",
        # travel and painting heights
        "16 cm",
        "8.4 cm–9 cm for fine lines (about 1.2 cm–1.6 cm wide)",
        "7.5 cm–8 cm for medium lines (about 1.9 cm–2.2 cm wide)",
        "6.4 cm–7 cm for wide fills (about 2.4 cm–2.8 cm wide)",
        "6 cm or lower triggers `contact_protection`",
        "hold X and Y fixed and slowly lift the flange straight up by 2 cm",
        # first and last bowl of the measured palette
        "black-looking X=40.5 cm Y=51.9 cm Z=8.8 cm",
        "light-blue-looking X=27.8 cm Y=25.4 cm Z=7.8 cm",
        # protocol line keeps its placeholders resolved
        "16 ordered",
        "32 native actions",
    )
    for value in expected:
        assert value in text, value
    assert text.count("-looking") == 10


def test_prompt_substitutes_every_placeholder():
    text = prompt(max_actions_per_call=4, max_steps_per_attempt=8)
    assert "4 ordered" in text
    assert "8 native actions" in text
    assert "{" not in text and "}" not in text


def test_prompt_keeps_the_measured_orientation_instruction():
    text = prompt()
    assert "omitting `orientation_rpy`" in text
    assert "submit_painting" in text
    assert 'observe="overhead"' in text


def test_prompt_starts_with_the_paint_check_instructions():
    text = prompt()
    assert text.index("Plan only this small stroke") < text.index("Worktable.")
    assert "Use eight `move_to` waypoints when the batch limit allows it" in text
    assert "descend to 8.7 cm and move through two nearby points at the same Z" in text


def test_prompt_limits_planning_to_the_next_stroke_batches():
    text = prompt()
    assert "briefly plan only the next one or two stroke batches" in text
    assert "leave the remaining coordinates for later turns" in text


def test_brush_coordinates_publish_the_reference_painting_height():
    payload = CENTIMETERS.payload(brush_coordinates().description())
    assert TABLE_HEIGHT_ABOVE_BASE_M == 0.078
    assert payload["table_height_above_base_cm"] == 7.8
    assert "table_height_above_base_m" not in payload
