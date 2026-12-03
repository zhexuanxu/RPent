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

import hashlib
import itertools
from collections import Counter

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from robots.rl.reward.robopaint_scorer import _srgb_to_lab
from tools.rl.jobs.build_robopaint_dataset import (
    CANVAS_SIZE,
    PAPER_RGB,
    _check_wordmark_glyphs,
    _compose,
    _has_full_square_background,
    _pigment_sets,
    _PigmentBalance,
    _save,
    _svg_mapping,
    _visible_mask,
    _wordmark,
)

MEASURED_PALETTE = [
    (1, 1, 1),
    (128, 31, 184),
    (243, 10, 12),
    (47, 59, 65),
    (248, 246, 230),
    (240, 149, 62),
    (225, 52, 22),
    (62, 98, 62),
    (26, 95, 141),
    (123, 189, 220),
]


def test_measured_contrast_sets_use_all_nine_painted_bowls() -> None:
    groups = _pigment_sets(MEASURED_PALETTE)
    assert len(groups) == 19
    assert set(itertools.chain.from_iterable(groups)) == set(MEASURED_PALETTE) - {
        (248, 246, 230)
    }
    bright = {MEASURED_PALETTE[bowl - 1] for bowl in (2, 3, 6, 7, 10)}
    paper_lab = _srgb_to_lab(np.asarray(PAPER_RGB))
    for group in groups:
        assert len(bright.intersection(group)) >= 2
        lab = _srgb_to_lab(np.asarray(group))
        assert np.all(np.linalg.norm(lab - paper_lab, axis=1) >= 19)
        assert all(
            np.linalg.norm(left - right) >= 55
            for left, right in itertools.combinations(lab, 2)
        )


def test_bright_balance_groups_red_bowls_and_keeps_contrast() -> None:
    groups = _pigment_sets(MEASURED_PALETTE)
    bright = {MEASURED_PALETTE[bowl - 1] for bowl in (2, 3, 6, 7, 10)}
    red, vermilion = MEASURED_PALETTE[2], MEASURED_PALETTE[6]
    balance = _PigmentBalance(groups, bright, (red, vermilion))
    ink_pixels = Counter()
    for sample in range(80):
        areas = (3000 + sample % 7 * 700, 2000)
        recipe = balance.choose((MEASURED_PALETTE[1], red), areas, bright)
        assert set(recipe) <= bright
        assert any(set(recipe) <= set(group) for group in groups)
        balance.record(recipe, areas)
        ink_pixels.update(dict(zip(recipe, areas, strict=True)))
    assert set(ink_pixels) == bright
    grouped = [area for rgb, area in ink_pixels.items() if rgb not in (red, vermilion)]
    grouped.append(ink_pixels[red] + ink_pixels[vermilion])
    assert all(0.23 <= area / ink_pixels.total() <= 0.27 for area in grouped)


def test_natural_pigments_still_use_an_admissible_palette() -> None:
    groups = _pigment_sets(MEASURED_PALETTE)
    bright = {MEASURED_PALETTE[bowl - 1] for bowl in (2, 3, 6, 7, 10)}
    green, orange = MEASURED_PALETTE[7], MEASURED_PALETTE[5]
    source_green, source_orange = (119, 178, 85), (193, 105, 79)
    mapping, pigments = _svg_mapping(
        [source_green], groups, bright, {source_green: green}
    )
    assert mapping == {source_green: green}
    assert green in pigments

    balance = _PigmentBalance(
        groups, bright, (MEASURED_PALETTE[2], MEASURED_PALETTE[6])
    )
    recipe = balance.choose(
        (orange, green), (9000, 1700), required={0: {green}, 1: {orange}}
    )
    assert recipe == (green, orange)
    mapping, pigments = _svg_mapping(
        [source_green, source_orange], groups, bright, {source_green: green}
    )
    assert mapping[source_green] == green
    assert set(mapping.values()) <= set(pigments) | {PAPER_RGB}
    white = (255, 255, 255)
    mapping, pigments = _svg_mapping(
        [white, source_orange], groups, bright, {}, allow_paper=False
    )
    assert set(mapping.values()) <= set(pigments)
    assert mapping[white] != mapping[source_orange]


def test_square_backdrops_are_rejected_without_rejecting_round_silhouettes() -> None:
    square = Image.new("L", (100, 100))
    circle = square.copy()
    ImageDraw.Draw(square).rectangle((10, 10, 90, 90), fill=255)
    ImageDraw.Draw(circle).ellipse((10, 10, 90, 90), fill=255)
    assert _has_full_square_background(square)
    assert not _has_full_square_background(circle)


def test_latin_only_font_fails_before_rendering_chinese_wordmarks() -> None:
    font = ImageFont.load_default(size=128)
    with pytest.raises(ValueError, match=r"missing project glyphs: .*问"):
        _check_wordmark_glyphs(font)


@pytest.mark.parametrize("style", ["letters", "underline", "outline"])
def test_wordmark_exports_visible_ink_on_paper(style, tmp_path) -> None:
    font = tmp_path / "bold.ttf"
    font.write_bytes(ImageFont.load_default(size=128).path.getvalue())
    colors = ((243, 10, 12), (123, 189, 220))
    paper = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
    image, alpha = _compose(paper, _wordmark("RoboPaint", font, colors, style, 0))
    mask = _visible_mask(image, paper, alpha)

    task, receipt = _save(tmp_path, "test", 2, "v2", image, mask, {})

    assert task["max_steps_per_attempt"] == 32
    assert receipt["validation"]["rgb_nonblank"] >= 0.03
    assert receipt["validation"]["lab_foreground"] >= 0.01
    assert (
        hashlib.sha256((tmp_path / task["subject_mask"]).read_bytes()).hexdigest()
        == (task["subject_mask_sha256"])
    )
    outside = np.asarray(mask) == 0
    assert np.all(np.asarray(image)[outside] == PAPER_RGB)
    assert np.all(np.any(np.asarray(image)[~outside] != PAPER_RGB, axis=1))
    assert set(colors) <= {color for _, color in image.getcolors(2048)}
    left, top, right, bottom = mask.getbbox()
    assert 24 < left < right < CANVAS_SIZE[0] - 24
    assert 24 < top < bottom < CANVAS_SIZE[1] - 24
    if style == "outline":
        assert image.getpixel((CANVAS_SIZE[0] // 2, top + 44)) == PAPER_RGB


def test_robopaint_wordmark_has_two_widely_separated_rows(tmp_path) -> None:
    font = tmp_path / "bold.ttf"
    font.write_bytes(ImageFont.load_default(size=128).path.getvalue())
    subject = _wordmark("RoboPaint", font, ((243, 10, 12),), "letters", 0)
    ink_rows = np.any(np.asarray(subject.getchannel("A")) >= 128, axis=1)
    bounds = np.where(np.diff(np.pad(ink_rows, 1).astype(int)))[0]
    assert len(bounds) == 4
    assert bounds[2] - bounds[1] >= 30


def test_stage2_rejects_ink_outside_its_mask(tmp_path) -> None:
    image = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
    mask = Image.new("L", CANVAS_SIZE, 0)
    ImageDraw.Draw(mask).rectangle((240, 240, 640, 440), fill=255)
    painter = ImageDraw.Draw(image)
    painter.rectangle((240, 240, 640, 440), fill=(243, 10, 12))
    painter.rectangle((800, 70, 940, 170), fill=(123, 189, 220))
    with pytest.raises(ValueError, match="paint outside its subject mask"):
        _save(tmp_path, "test", 2, "v2", image, mask, {})
