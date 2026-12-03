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

"""Build the versioned RoboPaint training catalog and image directories."""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import random
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as XML
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageColor, ImageDraw, ImageFont

from robots.rl.envs.robopaint import CANVAS_SIZE, PAPER_RGB
from robots.rl.reward.robopaint_scorer import (
    LAB_SIZE,
    _srgb_to_lab,
    lab_foreground,
    low_frequency_lab,
    non_blank_ratio,
)

TWEMOJI_REVISION = "7a3dad4a4da30497093dab22eafba135f02308e1"
TWEMOJI_URL = f"https://github.com/twitter/twemoji/tree/{TWEMOJI_REVISION}"
TWEMOJI_LICENSE = "https://creativecommons.org/licenses/by/4.0/"
CJK_FONT_SHA256 = "b5f0d1a190a7f9b43c310a8850630af12553df32c4c050543f9059732d9b4c0a"
CJK_FONT_SOURCE = (
    "https://github.com/notofonts/noto-cjk/blob/Sans2.004/Sans/OTF/"
    "SimplifiedChinese/NotoSansCJKsc-Bold.otf"
)
CJK_FONT_LICENSE = "OFL-1.1"
CJK_FONT_LICENSE_URL = "https://github.com/notofonts/noto-cjk/blob/Sans2.004/LICENSE"
DEFAULT_WHITELIST = Path(__file__).with_name("robopaint_twemoji_whitelist.json")
COUNTS = {
    "stage1": 400,
    "stage2-procedural": 210,
    "stage2-twemoji": 250,
    "stage2-wordmark": 40,
    "stage3": 400,
}
PHOTO_CATEGORIES = {"A": 140, "B": 140, "C": 120}
MIN_PIGMENT_DELTA_E = 55.0
MIN_PAPER_DELTA_E = 19.0
BRIGHT_BOWLS = {2: "purple", 3: "red", 6: "orange", 7: "vermilion", 10: "light_blue"}
_TWEMOJI_PAINT_BOWLS = {
    "1f331": {"#77B255": 8},
    "1f335": {"#77B255": 8, "#3E721D": 8},
    "1f340": {"#77B255": 8},
    "1f435": {"#BF6952": 4, "#D79E84": 6, "#292F33": 4, "#642116": 4},
    "1f438": {"#77B255": 8, "#C6E5B3": 8, "#292F33": 2, "#5C913B": 2},
    "1f43b": {"#C1694F": 6, "#D99E82": 6, "#E6AAAA": 4, "#DD2E44": 4, "#272B2B": 4},
    "1f95f": {"#FFD983": 6, "#FFAC33": 4, "#FFCC4D": 4},
    "2618": {"#77B255": 8},
}
_TWEMOJI_OPAQUE_FILLS = frozenset(
    "1f351 1f3a8 1f3a9 1f3c1 1f3cf 1f3db 1f3e8 1f48a 1f4b0 1f54c 1f54d "
    "1f69a 1f6df 1f6f4 1f94a 1f99d 1f9b7 1f9f0 1f9fc 2708".split()
)
_PROCEDURAL_PAINT_BOWLS = {
    "balloon": {0: tuple(BRIGHT_BOWLS)},
    "snowman": {0: (10,), 2: (3, 6, 7)},
    "sunrise": {2: (3, 6, 7)},
    "tree": {0: (8,), 1: (6,)},
    "turtle": {0: (8,), 1: (6,)},
    "watermelon": {0: (3, 7), 2: (8,)},
}
PRIMARY_WORDS = ("无问", "正行", "具身", "RPent", "RLinf")
SUPPORTING_WORDS = ("芯穹", "智能", "AI", "EDI", "RoboPaint")
WORDMARK_STYLES = ("letters", "underline", "outline")
MIN_RGB_FOREGROUND = 0.03
MIN_LAB_FOREGROUND = 0.01
MIN_SUBJECT = 0.03
PHOTO_AUDIT = (
    "stage3-sources-and-licenses.jsonl",
    "stage3-human-review.jsonl",
    "stage3-exclusions.jsonl",
    "stage3-siglip-risk.jsonl",
    "stage3-screening-summary.json",
)
PHOTO_REVIEW_REVISION = (
    "stage3-review-plan.jsonl",
    "stage3-review-delta.jsonl",
    "stage3-review-delta-summary.json",
)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _palette(path: Path) -> list[tuple[int, int, int]]:
    data = json.loads(path.read_text(encoding="utf-8"))["UNITY_PALETTE_10"]
    if len(data) != 10 or any(
        len(rgb) != 3
        or any(type(channel) is not int or not 0 <= channel <= 255 for channel in rgb)
        for rgb in data
    ):
        raise ValueError("UNITY_PALETTE_10 must give ten measured integer RGB triplets")
    return [tuple(rgb) for rgb in data]


def _pigment_sets(
    palette: list[tuple[int, int, int]],
) -> list[tuple[tuple[int, int, int], ...]]:
    bright = {palette[bowl - 1] for bowl in BRIGHT_BOWLS}
    lab = {rgb: _srgb_to_lab(np.asarray(rgb)) for rgb in (*palette, PAPER_RGB)}
    colors = [
        rgb
        for rgb in palette
        if np.linalg.norm(lab[rgb] - lab[PAPER_RGB]) >= MIN_PAPER_DELTA_E
    ]
    sets = [
        group
        for group in itertools.combinations(colors, 3)
        if len(bright.intersection(group)) >= 2
        and all(
            np.linalg.norm(lab[left] - lab[right]) >= MIN_PIGMENT_DELTA_E
            for left, right in itertools.combinations(group, 2)
        )
    ]
    covered = set(itertools.chain.from_iterable(sets))
    if len(covered) != 9:
        raise ValueError(
            f"Expected all nine non-paper pigments in contrast sets, found {len(covered)}"
        )
    return sets


class _PigmentBalance:
    """Allocate valid recipes using the visible area already assigned to each hue."""

    def __init__(
        self, groups: list[tuple], bright: set[tuple], red_pair: tuple[tuple, tuple]
    ) -> None:
        self.options = {
            count: tuple(
                dict.fromkeys(
                    option
                    for group in groups
                    for option in itertools.permutations(group, count)
                )
            )
            for count in (1, 2, 3)
        }
        red, vermilion = red_pair
        self.hues = {rgb: rgb for (rgb,) in self.options[1]}
        self.hues[vermilion] = red
        self.hue_pixels: Counter[tuple] = Counter()
        self.bowl_pixels: Counter[tuple] = Counter()
        self.priority = {rgb: 3 if rgb in bright else 1 for rgb in self.hues}

    def choose(
        self,
        colors: tuple,
        areas: tuple[int, ...],
        eligible: set[tuple] | None = None,
        required: dict[int, set[tuple]] | None = None,
    ) -> tuple:
        def cost(candidate: tuple) -> tuple[float, int, int]:
            hue_cost = bowl_cost = changed = 0
            for old, rgb, area in zip(colors, candidate, areas, strict=True):
                hue = self.hues[rgb]
                hue_cost += (
                    area * (2 * self.hue_pixels[hue] + area) / self.priority[rgb]
                )
                bowl_cost += area * self.bowl_pixels[rgb]
                changed += area if rgb != old else 0
            return hue_cost, bowl_cost, changed

        return min(
            (
                recipe
                for recipe in self.options[len(colors)]
                if eligible is None or all(rgb in eligible for rgb in recipe)
                if required is None
                or all(recipe[slot] in allowed for slot, allowed in required.items())
            ),
            key=cost,
        )

    def record(self, colors: tuple, areas: tuple[int, ...]) -> None:
        for rgb, area in zip(colors, areas, strict=True):
            self.hue_pixels[self.hues[rgb]] += area
            self.bowl_pixels[rgb] += area


def _ink_areas(image: Image.Image, colors: tuple) -> tuple[int, ...]:
    pixels = {rgb: area for area, rgb in image.getcolors(8192)}
    return tuple(pixels.get(rgb, 0) for rgb in colors)


def _foreground_stats(
    image: Image.Image, mask: Image.Image | None = None
) -> dict[str, float]:
    if image.mode != "RGB" or image.size != CANVAS_SIZE:
        raise ValueError(
            f"Expected an RGB canvas of {CANVAS_SIZE}, found {image.mode} {image.size}"
        )
    rgb = non_blank_ratio(np.asarray(image))
    lab = float(np.mean(lab_foreground(low_frequency_lab(image))))
    if rgb < MIN_RGB_FOREGROUND or lab < MIN_LAB_FOREGROUND:
        raise ValueError(
            f"Reference fails foreground thresholds (RGB {rgb:.5f}, LAB {lab:.5f})"
        )
    stats = {"rgb_nonblank": rgb, "lab_foreground": lab}
    if mask is not None:
        if mask.size != CANVAS_SIZE or mask.mode != "L":
            raise ValueError("Subject mask must match the reference as a grayscale PNG")
        raw = float(np.mean(np.asarray(mask) >= 128))
        coarse = float(
            np.mean(np.asarray(mask.resize(LAB_SIZE, Image.Resampling.BOX)) >= 128)
        )
        if raw < MIN_SUBJECT or coarse < MIN_LAB_FOREGROUND:
            raise ValueError(
                f"Subject mask fails coverage checks (raw {raw:.5f}, grid {coarse:.5f})"
            )
        stats.update(subject_ratio=raw, subject_grid_ratio=coarse)
    return stats


def _save(
    root: Path,
    name: str,
    stage: int,
    version: str,
    image: Image.Image,
    mask: Image.Image | None,
    provenance: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if stage in {1, 2}:
        _check_paper(image, mask)
    metrics = _foreground_stats(image, mask)
    folder = root / f"stage{stage}" / name
    folder.mkdir(parents=True)
    reference = folder / "reference.png"
    image.save(reference, compress_level=6)
    task = {
        "environment": "robopaint",
        "task_name": name,
        "goal": "Reproduce the provided reference image.",
        "stage": stage,
        "seed": 107,
        "dataset_version": version,
        "reference_image": reference.relative_to(root).as_posix(),
        "reference_sha256": _digest(reference),
        "max_attempts": 1,
        "max_steps_per_attempt": 32,
    }
    if mask is not None:
        mask_file = folder / "subject_mask.png"
        mask.save(mask_file, compress_level=6)
        task.update(
            subject_mask=mask_file.relative_to(root).as_posix(),
            subject_mask_sha256=_digest(mask_file),
        )
    receipt = {"task_name": name, "stage": stage, **provenance, "validation": metrics}
    return task, receipt


_BASIC_FAMILIES = (
    ("1A", 65, ("stroke", "stripes")),
    ("1B", 55, ("cross", "grid", "checker")),
    ("1C", 70, ("circle", "rings", "dots")),
    ("1D", 70, ("box", "triangle", "diamond", "star")),
    ("1E", 75, ("blocks",)),
    ("1F", 35, ("digit", "letter")),
)
_MONO_BASICS = {"stroke", "circle", "digit", "letter", "wordmark"}
_GENERATED_LICENSE = {
    "creator": "The RPent Authors",
    "license": "Apache-2.0",
    "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
}


def _basics(family: str, rng: random.Random, pigment: tuple, font: Path) -> Image.Image:
    canvas = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
    draw = ImageDraw.Draw(canvas)
    cx, cy = rng.randint(450, 570), rng.randint(320, 400)
    x_radius, y_radius = rng.randint(230, 286), rng.randint(157, 218)
    left, right, top, bottom = (
        cx - x_radius,
        cx + x_radius,
        cy - y_radius,
        cy + y_radius,
    )
    a, b, c = pigment
    width = rng.randint(64, 93)
    if family == "stroke":
        tilt = rng.randint(-130, 130)
        draw.line([(left, cy - tilt), (right, cy + tilt)], fill=a, width=width)
    elif family == "cross":
        draw.line([(left, cy), (right, cy)], fill=a, width=width)
        draw.line([(cx, top), (cx, bottom)], fill=b, width=width)
    elif family == "stripes":
        for delta, color in zip((-130, 0, 130), pigment, strict=True):
            draw.line(
                [(cx + delta, top), (cx + delta, bottom)], fill=color, width=width
            )
    elif family == "grid":
        for delta in (-135, 0, 135):
            draw.line([(cx + delta, top), (cx + delta, bottom)], fill=a, width=36)
        for delta in (-106, 0, 106):
            draw.line([(left, cy + delta), (right, cy + delta)], fill=b, width=36)
    elif family == "checker":
        tile = rng.randint(82, 109)
        for row, column in itertools.product(range(3), range(4)):
            x, y = cx + (column - 2) * tile, cy + (row - 1) * tile - tile // 2
            draw.rectangle((x, y, x + tile, y + tile), fill=pigment[(row + column) % 2])
    elif family in {"circle", "rings"}:
        radius = min(x_radius, y_radius)
        bounds = (cx - radius, cy - radius, cx + radius, cy + radius)
        if family == "circle":
            draw.ellipse(bounds, fill=a)
        else:
            draw.ellipse(bounds, outline=a, width=width)
            draw.ellipse((cx - 42, cy - 42, cx + 42, cy + 42), fill=b)
    elif family == "dots":
        radius = rng.randint(33, 53)
        for dx, dy in itertools.product((-124, 0, 124), (-98, 98)):
            draw.ellipse(
                (
                    cx + dx - radius,
                    cy + dy - radius,
                    cx + dx + radius,
                    cy + dy + radius,
                ),
                fill=a if dy < 0 else b,
            )
    elif family == "box":
        draw.rectangle((left, top, right, bottom), outline=a, width=width)
        draw.rectangle((cx - 52, cy - 49, cx + 52, cy + 49), fill=b)
    elif family == "triangle":
        draw.polygon([(cx, top), (right, bottom), (left, bottom)], fill=a)
        draw.line(
            [(left + 90, bottom - 55), (right - 90, bottom - 55)], fill=b, width=36
        )
    elif family == "diamond":
        draw.polygon([(cx, top), (right, cy), (cx, bottom), (left, cy)], fill=a)
        draw.rectangle((cx - 43, cy - 36, cx + 43, cy + 36), fill=b)
    elif family == "star":
        draw.polygon(
            [
                (cx, top),
                (cx + 52, cy - 51),
                (right, cy - 49),
                (cx + 96, cy + 39),
                (cx + 146, bottom),
                (cx, cy + 88),
                (cx - 146, bottom),
                (cx - 96, cy + 39),
                (left, cy - 49),
                (cx - 52, cy - 51),
            ],
            fill=a,
        )
        draw.ellipse((cx - 36, cy - 36, cx + 36, cy + 36), fill=b)
    elif family == "blocks":
        draw.rectangle((left, top, cx - 16, bottom), fill=a)
        draw.rectangle((cx + 16, top, right, cy - 10), fill=b)
        draw.rectangle((cx + 16, cy + 10, right, bottom), fill=c)
    else:
        glyphs = "023456789" if family == "digit" else "AEFHLMNPRSTUVWXYZ"
        face = ImageFont.truetype(str(font), rng.randint(390, 445))
        draw.text((cx, cy), rng.choice(glyphs), font=face, fill=a, anchor="mm")
    return canvas


def _check_wordmark_glyphs(face: ImageFont.FreeTypeFont) -> None:
    missing_glyph = bytes(face.getmask(chr(0x10FFFF), mode="L"))
    characters = set("".join((*PRIMARY_WORDS, *SUPPORTING_WORDS)))
    missing = []
    for char in sorted(characters):
        pixels = bytes(face.getmask(char, mode="L"))
        if pixels == missing_glyph or not any(pixels):
            missing.append(char)
    if missing:
        raise ValueError(f"CJK font is missing project glyphs: {''.join(missing)}")


def _cjk_font_provenance(path: Path) -> dict[str, str]:
    sha256 = _digest(path)
    if sha256 != CJK_FONT_SHA256:
        raise ValueError(
            f"Expected Noto Sans CJK SC Bold (Sans2.004 SHA-256 {CJK_FONT_SHA256}), "
            f"found {sha256}"
        )
    _check_wordmark_glyphs(ImageFont.truetype(str(path), 128))
    return {
        "cjk_font": "Noto Sans CJK SC Bold",
        "cjk_font_sha256": sha256,
        "cjk_font_source_url": CJK_FONT_SOURCE,
        "cjk_font_license": CJK_FONT_LICENSE,
        "cjk_font_license_url": CJK_FONT_LICENSE_URL,
    }


def _wordmark(
    text: str, font: Path, colors: tuple, style: str, variant: int
) -> Image.Image:
    cycle = variant // len(PRIMARY_WORDS)
    rows = ("Robo", "Paint") if text == "RoboPaint" else (text,)
    spacing = 10 + cycle * 3
    line_gap = 42
    max_width = 856 - (variant % 5) * 10
    if style == "outline":
        max_width -= 80
    size = 369
    if text.isascii():
        size = 298 if len(text) <= 3 else 308
    if len(rows) == 2:
        size = 276
    stroke = 2 if len(rows) == 2 else 0
    while True:
        face = ImageFont.truetype(str(font), size)
        layouts = []
        for row in rows:
            bounds = [
                face.getbbox(char, anchor="ls", stroke_width=stroke) for char in row
            ]
            widths = [right - left for left, _, right, _ in bounds]
            row_width = sum(widths) + spacing * (len(row) - 1)
            layouts.append((row, bounds, widths, row_width))
        width = max(layout[3] for layout in layouts)
        if width <= max_width:
            break
        size = min(size - 1, size * max_width // width)

    subject = Image.new("RGBA", CANVAS_SIZE)
    draw = ImageDraw.Draw(subject)
    vertical_bounds = [
        (min(rect[1] for rect in bounds), max(rect[3] for rect in bounds))
        for _, bounds, _, _ in layouts
    ]
    height = sum(bottom - top for top, bottom in vertical_bounds) + line_gap * (
        len(rows) - 1
    )
    x_start = (CANVAS_SIZE[0] - width) // 2
    y_start = (CANVAS_SIZE[1] - height) // 2 - (35 if style == "underline" else 0)
    row_y = y_start
    index = 0
    for (row, bounds, widths, row_width), (top, bottom) in zip(
        layouts, vertical_bounds, strict=True
    ):
        x = (CANVAS_SIZE[0] - row_width) // 2
        for rect, glyph_width, char in zip(bounds, widths, row, strict=True):
            color = colors[index % len(colors)]
            draw.text(
                (x - rect[0], row_y - top),
                char,
                font=face,
                fill=color,
                anchor="ls",
                stroke_width=stroke,
                stroke_fill=color,
            )
            index += 1
            x += glyph_width + spacing
        row_y += bottom - top + line_gap
    if style == "underline":
        y = y_start + height + 36
        draw.line((x_start, y, x_start + width, y), fill=colors[-1], width=34)
    elif style == "outline":
        draw.rounded_rectangle(
            (
                x_start - 62,
                y_start - 62,
                x_start + width + 62,
                y_start + height + 62,
            ),
            radius=52,
            outline=colors[-1],
            width=34,
        )
    return subject


_OBJECTS = {
    "house": (
        ("box", (15, 39, 85, 91), 0),
        ("poly", (5, 43, 50, 9, 95, 43), 1),
        ("box", (43, 65, 60, 91), 2),
        ("box", (23, 51, 36, 64), 2),
    ),
    "tent": (
        ("poly", (10, 83, 48, 16, 91, 83), 0),
        ("poly", (37, 83, 50, 49, 65, 83), 2),
    ),
    "sailboat": (
        ("poly", (47, 8, 47, 65, 12, 65), 0),
        ("poly", (54, 20, 86, 65, 54, 65), 1),
        ("poly", (4, 71, 96, 71, 80, 90, 21, 90), 0),
    ),
    "balloon": (
        ("oval", (20, 4, 80, 68), 0),
        ("poly", (49, 62, 57, 72, 43, 72), 0),
        ("poly", (47, 71, 53, 71, 60, 82, 56, 90, 48, 98, 43, 94, 51, 86, 54, 82), 1),
    ),
    "rocket": (
        ("poly", (35, 29, 50, 5, 65, 29, 64, 76, 36, 76), 0),
        ("poly", (37, 55, 17, 81, 38, 76), 1),
        ("poly", (65, 55, 83, 81, 64, 76), 1),
        ("oval", (43, 34, 57, 48), 2),
        ("poly", (43, 80, 57, 80, 50, 97), 1),
    ),
    "umbrella": (
        ("oval", (4, 9, 96, 78), 0),
        ("clear", (0, 49, 100, 78), 0),
        ("box", (48, 48, 54, 86), 1),
        ("box", (43, 82, 54, 89), 1),
    ),
    "tree": (
        ("box", (42, 54, 58, 94), 1),
        ("oval", (15, 15, 85, 65), 0),
        ("poly", (21, 58, 50, 14, 80, 58), 0),
    ),
    "flower": (
        ("box", (47, 47, 53, 96), 1),
        ("oval", (50, 63, 78, 80), 1),
        ("oval", (23, 9, 76, 61), 0),
        ("oval", (11, 24, 88, 54), 0),
        ("oval", (39, 25, 61, 47), 2),
    ),
    "apple": (
        ("oval", (15, 24, 62, 89), 0),
        ("oval", (36, 24, 83, 89), 0),
        ("poly", (47, 27, 56, 8, 61, 10, 51, 28), 1),
        ("oval", (55, 7, 76, 22), 1),
        ("oval", (24, 42, 34, 57), 2),
    ),
    "fish": (
        ("poly", (72, 52, 95, 28, 95, 77), 0),
        ("oval", (5, 26, 79, 78), 0),
        ("oval", (19, 42, 29, 52), 2),
    ),
    "cat": (
        ("poly", (21, 45, 20, 11, 45, 31, 57, 31, 81, 11, 80, 45), 0),
        ("oval", (17, 29, 84, 84), 0),
        ("oval", (33, 48, 40, 56), 2),
        ("oval", (60, 48, 67, 56), 2),
        ("poly", (45, 61, 55, 61, 50, 68), 2),
    ),
    "turtle": (
        ("poly", (6, 53, 28, 50, 28, 63), 0),
        ("poly", (25, 56, 44, 59, 32, 82, 18, 82), 0),
        ("poly", (52, 59, 70, 55, 76, 77, 60, 77), 0),
        ("oval", (63, 43, 94, 65), 0),
        ("oval", (15, 23, 76, 68), 0),
        ("poly", (26, 52, 32, 39, 48, 31, 61, 38, 67, 53), 1),
        ("oval", (82, 48, 87, 53), 1),
    ),
    "mushroom": (
        ("box", (43, 43, 58, 91), 1),
        ("oval", (5, 9, 95, 71), 0),
        ("clear", (0, 50, 100, 71), 0),
        ("box", (43, 50, 58, 91), 1),
        ("oval", (26, 30, 36, 39), 2),
        ("oval", (55, 22, 68, 34), 2),
    ),
    "snowman": (
        ("oval", (20, 39, 80, 94), 0),
        ("oval", (29, 14, 71, 52), 0),
        ("box", (31, 6, 70, 18), 1),
        ("oval", (42, 26, 47, 31), 1),
        ("oval", (53, 26, 58, 31), 1),
        ("poly", (46, 33, 62, 36, 46, 40), 2),
    ),
    "mountain": (
        ("poly", (3, 86, 47, 15, 83, 86), 0),
        ("poly", (55, 86, 78, 46, 97, 86), 1),
        ("poly", (36, 33, 47, 15, 58, 34, 48, 28), 2),
    ),
    "lighthouse": (
        ("poly", (30, 93, 41, 30, 59, 30, 70, 93), 0),
        ("box", (39, 20, 61, 36), 2),
        ("poly", (33, 23, 50, 10, 67, 23), 0),
        ("poly", (35, 63, 65, 63, 68, 76, 32, 76), 2),
    ),
    "windmill": (
        ("poly", (27, 92, 41, 45, 60, 45, 74, 92), 0),
        ("box", (12, 36, 88, 48), 2),
        ("box", (44, 7, 56, 78), 2),
        ("box", (45, 74, 55, 90), 1),
        ("oval", (43, 35, 58, 50), 0),
    ),
    "castle": (
        ("box", (12, 30, 29, 87), 0),
        ("box", (72, 30, 89, 87), 0),
        ("box", (24, 49, 77, 87), 0),
        ("box", (39, 37, 62, 60), 0),
        ("poly", (8, 34, 20, 15, 33, 34), 2),
        ("poly", (68, 34, 80, 15, 93, 34), 2),
        ("box", (44, 65, 57, 87), 1),
    ),
    "watermelon": (
        ("oval", (8, 17, 92, 90), 2),
        ("clear", (0, 0, 100, 47), 0),
        ("oval", (14, 25, 86, 80), 0),
        ("clear", (0, 0, 100, 47), 0),
        ("oval", (32, 58, 40, 65), 2),
        ("oval", (60, 58, 68, 65), 2),
        ("oval", (46, 67, 54, 74), 2),
    ),
    "grapes": (
        ("box", (47, 8, 53, 36), 2),
        ("oval", (51, 11, 74, 26), 2),
        ("oval", (20, 23, 43, 45), 0),
        ("oval", (37, 25, 61, 49), 0),
        ("oval", (57, 23, 81, 45), 0),
        ("oval", (26, 40, 50, 64), 0),
        ("oval", (48, 40, 72, 64), 0),
        ("oval", (36, 57, 61, 82), 0),
        ("oval", (27, 29, 34, 36), 1),
    ),
    "butterfly": (
        ("oval", (8, 19, 47, 63), 0),
        ("oval", (53, 19, 92, 63), 0),
        ("oval", (16, 50, 47, 80), 0),
        ("oval", (53, 50, 84, 80), 0),
        ("oval", (44, 24, 56, 77), 2),
        ("oval", (20, 34, 37, 51), 1),
        ("oval", (63, 34, 80, 51), 1),
    ),
    "whale": (
        ("oval", (6, 40, 77, 81), 0),
        ("poly", (60, 70, 93, 39, 93, 62, 68, 80), 0),
        ("oval", (19, 51, 26, 58), 2),
        ("poly", (41, 39, 27, 20, 32, 15, 44, 29, 53, 16, 59, 21, 48, 38), 2),
    ),
    "sunrise": (
        ("oval", (25, 9, 57, 41), 2),
        ("poly", (3, 86, 47, 30, 83, 86), 0),
        ("poly", (55, 86, 78, 50, 97, 86), 1),
    ),
}


def _draw_object(name: str, colors: tuple, rng: random.Random) -> Image.Image:
    size = rng.randint(348, 432)
    offset = (rng.randint(465, 558) - size // 2, rng.randint(327, 406) - size // 2)
    texture = Image.new("RGBA", CANVAS_SIZE)
    brush = ImageDraw.Draw(texture)
    shapes = {
        "box": brush.rectangle,
        "oval": brush.ellipse,
        "poly": brush.polygon,
        "clear": brush.rectangle,
    }
    for kind, coordinates, pigment in _OBJECTS[name]:
        pixels = tuple(
            offset[axis % 2] + round(value * size / 100)
            for axis, value in enumerate(coordinates)
        )
        color = (0, 0, 0, 0) if kind == "clear" else colors[pigment]
        shapes[kind](pixels, fill=color)
    return texture


def _compose(
    background: Image.Image, subject: Image.Image
) -> tuple[Image.Image, Image.Image]:
    alpha = subject.getchannel("A")
    image = Image.composite(subject.convert("RGB"), background, alpha)
    return image, alpha


def _visible_mask(
    image: Image.Image, paper: Image.Image, mask: Image.Image
) -> Image.Image:
    difference = ImageChops.difference(image, paper)
    red, green, blue = difference.split()
    changed = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    return ImageChops.multiply(mask, changed.point([0] + [255] * 255))


def _check_paper(image: Image.Image, mask: Image.Image | None) -> None:
    paper = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
    for box in (
        (0, 0, CANVAS_SIZE[0], 24),
        (0, CANVAS_SIZE[1] - 24, *CANVAS_SIZE),
        (0, 0, 24, CANVAS_SIZE[1]),
        (CANVAS_SIZE[0] - 24, 0, *CANVAS_SIZE),
    ):
        if ImageChops.difference(image.crop(box), paper.crop(box)).getbbox():
            raise ValueError("Programmatic reference has ink at the paper edge")
    if mask is not None:
        outside = mask.point([255] + [0] * 255)
        if ImageChops.difference(
            Image.composite(image, paper, outside), paper
        ).getbbox():
            raise ValueError(
                "Programmatic reference has paint outside its subject mask"
            )


def _visibility(
    image: Image.Image, background: Image.Image, mask: Image.Image
) -> tuple[float, float]:
    opaque = np.asarray(mask) == 255
    actual = np.asarray(image, dtype=np.int16)[opaque]
    if not actual.size:
        return 0.0, 0.0
    underlay = np.asarray(background, dtype=np.int16)[opaque]
    visible = np.max(np.abs(actual - underlay), axis=1) > 22
    packed = actual.astype(np.int32) @ np.asarray([65536, 256, 1])
    packed_colors, indices, pixels = np.unique(
        packed, return_inverse=True, return_counts=True
    )
    per_color = np.bincount(indices, weights=visible, minlength=len(pixels)) / pixels
    paper = PAPER_RGB[0] * 65536 + PAPER_RGB[1] * 256 + PAPER_RGB[2]
    substantial = (pixels >= max(96, len(packed) * 0.015)) & (packed_colors != paper)
    return float(np.mean(visible)), float(np.min(per_color[substantial], initial=1.0))


def _svg_paints(
    svg: XML.Element,
) -> list[tuple[XML.Element, str, tuple[int, int, int]]]:
    paints = []
    permitted_tags = {
        "svg",
        "g",
        "path",
        "polygon",
        "polyline",
        "rect",
        "circle",
        "ellipse",
        "line",
    }
    pending = [(svg, False)]
    while pending:
        element, inherits_fill = pending.pop()
        kind = element.tag.rsplit("}", 1)[-1]
        if kind not in permitted_tags or "style" in element.attrib:
            raise ValueError("SVG contains unsupported paint or geometry")
        for attribute in ("fill", "stroke"):
            value = element.get(attribute)
            if value is not None and value != "none":
                color = ImageColor.getrgb(value)
                if len(color) != 3:
                    raise ValueError("SVG paint must be an RGB triplet")
                paints.append((element, attribute, color))
        has_fill = inherits_fill or "fill" in element.attrib
        if not has_fill and kind not in {"svg", "g", "line"}:
            paints.append((element, "fill", (0, 0, 0)))
        pending.extend((child, has_fill) for child in reversed(element))
    return paints


def _svg_mapping(
    original: list[tuple],
    groups: list[tuple],
    bright: set[tuple],
    fixed: dict[tuple, tuple],
    allow_paper: bool = True,
) -> tuple[dict, tuple]:
    colors = tuple(dict.fromkeys(original))
    source = _srgb_to_lab(np.asarray(colors))
    separation = np.linalg.norm(source[:, None, :] - source[None, :, :], axis=2)
    meaningful = np.triu(separation >= 30, k=1)
    choices = np.asarray(list(itertools.product(range(4), repeat=len(colors))))
    collapsed = (choices[:, :, None] == choices[:, None, :]) & meaningful
    penalties = 24 * collapsed.sum(axis=(1, 2))
    best = None
    for pigments in groups:
        allowed = (*pigments, PAPER_RGB)
        if any(ink not in allowed for ink in fixed.values()):
            continue
        target = _srgb_to_lab(np.asarray(allowed))
        cost = np.linalg.norm(source[:, None, :] - target[None, :, :], axis=2)
        # Preserve contrast between distinct source paints as well as hue.
        distances = cost[np.arange(len(colors)), choices].mean(axis=1)
        scores = distances + penalties
        paper_boxes = choices == 3
        scores[np.all(paper_boxes, axis=1)] = np.inf
        if not allow_paper:
            scores[np.any(paper_boxes, axis=1)] = np.inf
        for source_rgb, ink in fixed.items():
            scores[choices[:, colors.index(source_rgb)] != allowed.index(ink)] = np.inf
        for color_index, rgb in enumerate(pigments):
            if rgb not in bright and rgb not in fixed.values():
                monochrome = np.all((choices == color_index) | (choices == 3), axis=1)
                scores[monochrome] = np.inf
        index = int(np.argmin(scores))
        if not np.isfinite(scores[index]):
            continue
        decision = (
            float(scores[index]),
            dict(
                zip(
                    colors,
                    (allowed[color_index] for color_index in choices[index]),
                    strict=True,
                )
            ),
            pigments,
        )
        if best is None or decision[0] < best[0]:
            best = decision
    if best is None:
        raise ValueError("SVG has no admissible palette mapping")
    return best[1], best[2]


def _has_full_square_background(alpha: Image.Image) -> bool:
    box = alpha.getbbox()
    if box is None:
        return False
    opaque = np.asarray(alpha.crop(box)) >= 128
    height, width = opaque.shape
    return 0.9 <= width / height <= 1.1 and float(opaque.mean()) >= 0.91


def _twemoji(
    path: Path,
    groups: list[tuple],
    rng: random.Random,
    bright: set[tuple],
    palette: list[tuple],
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    from cairosvg import svg2png

    svg = XML.fromstring(path.read_bytes())
    paints = _svg_paints(svg)
    originals = [color for _, _, color in paints]
    if not 1 <= len(set(originals)) <= 5:
        raise ValueError("Expected one to five source paints")
    fixed = {
        ImageColor.getrgb(source): palette[bowl - 1]
        for source, bowl in _TWEMOJI_PAINT_BOWLS.get(path.stem, {}).items()
    }
    allow_paper = path.stem not in _TWEMOJI_OPAQUE_FILLS
    mapping, pigments = _svg_mapping(
        originals, groups, bright, fixed, allow_paper=allow_paper
    )
    for element, attribute, color in paints:
        element.set(attribute, "#%02x%02x%02x" % mapping[color])
    size = rng.randint(390, 429)
    icon = Image.open(
        io.BytesIO(
            svg2png(
                bytestring=XML.tostring(svg),
                output_width=size,
                output_height=size,
            )
        )
    ).convert("RGBA")
    if _has_full_square_background(icon.getchannel("A")):
        raise ValueError("SVG foreground fills a square backdrop")
    subject = Image.new("RGBA", CANVAS_SIZE)
    subject.paste(
        icon, (rng.randint(465, 558) - size // 2, rng.randint(323, 402) - size // 2)
    )
    paper = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
    image, mask = _compose(paper, subject)
    total_visibility, color_visibility = _visibility(image, paper, mask)
    if total_visibility < 0.84 or color_visibility < 0.90:
        raise ValueError("Mapped foreground loses contrast against paper")
    mask = _visible_mask(image, paper, mask)
    if _has_full_square_background(mask):
        raise ValueError("Mapped SVG foreground fills a square backdrop")
    return (
        image,
        mask,
        {
            "pigments": pigments,
            "painted_pigments": [rgb for rgb in pigments if rgb in mapping.values()],
            "subject_visibility": total_visibility,
            "min_substantial_color_visibility": color_visibility,
            "svg_rgb_mapping": {str(rgb): mapped for rgb, mapped in mapping.items()},
            **(
                {"native_pigment_overrides": _TWEMOJI_PAINT_BOWLS[path.stem]}
                if fixed
                else {}
            ),
            **({"opaque_source_fills": True} if not allow_paper else {}),
        },
    )


def _twemoji_receipt(
    asset: Path, family: str, mapping: dict[str, Any]
) -> dict[str, Any]:
    return {
        "kind": "stage2-twemoji",
        "family": family,
        "background": "paper",
        "layered": False,
        "original_filename": asset.name,
        "original_sha256": _digest(asset),
        "commit": TWEMOJI_REVISION,
        "source_url": f"{TWEMOJI_URL}/assets/svg/{asset.name}",
        "credit": "Twitter, Inc. and other Twemoji contributors",
        "license": "CC BY 4.0",
        "license_url": TWEMOJI_LICENSE,
        "modifications": [
            "Mapped vector fill and stroke colors to on-paper pigment LAB",
            "Rasterized antialiased and rescaled",
            "Composited over uncolored paper",
            "Exported visible subject alpha as a grayscale PNG",
        ],
        **mapping,
    }


def _generated(
    root: Path,
    args: argparse.Namespace,
    groups: list[tuple],
    bright: set[tuple],
    palette: list[tuple],
    font_receipt: dict[str, str],
) -> tuple[list, list, list]:
    tasks, provenance, rejected = [], [], []
    rng = random.Random(args.seed)
    geometry_rng = random.Random()
    paper = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
    red_pair = (palette[2], palette[6])
    dark = {rgb for group in groups for rgb in group} - bright
    mono_counts: Counter[str] = Counter()
    params = tuple(_OBJECTS)
    basics = (
        (subset, shapes[index % len(shapes)])
        for subset, count, shapes in _BASIC_FAMILIES
        for index in range(count)
    )
    basic_balance = _PigmentBalance(groups, bright, red_pair)
    for index, (subset, family) in enumerate(basics, 1):
        mono = family in _MONO_BASICS
        mono_counts[family] += 1
        for _ in range(16):
            colors = rng.sample(rng.choice(groups), 3)
            eligible = None
            if mono:
                prefer_bright = mono_counts[family] % 5 != 0
                colors.sort(key=lambda rgb: (rgb in bright) != prefer_bright)
                eligible = bright if prefer_bright else dark
            painted = 1 if mono else 3 if family in {"stripes", "blocks"} else 2
            geometry_rng.setstate(rng.getstate())
            image = _basics(family, rng, colors, args.font)
            original = tuple(colors[:painted])
            inks = basic_balance.choose(original, _ink_areas(image, original), eligible)
            if inks != original:
                colors[:painted] = inks
                image = _basics(family, geometry_rng, colors, args.font)
            receipt = {
                "kind": "stage1",
                "subset": subset,
                "family": family,
                "background": "paper",
                "painted_pigments": inks,
                **_GENERATED_LICENSE,
            }
            try:
                task, receipt = _save(
                    root,
                    f"stage1_{index:04d}",
                    1,
                    args.dataset_version,
                    image,
                    None,
                    receipt,
                )
            except ValueError:
                continue
            tasks.append(task)
            provenance.append(receipt)
            basic_balance.record(inks, _ink_areas(image, inks))
            break
        else:
            raise ValueError(f"No admissible Stage 1 reference for {family}")

    wordmark_texts = {
        1: PRIMARY_WORDS * 4 + SUPPORTING_WORDS * 2,
        2: PRIMARY_WORDS * 5 + SUPPORTING_WORDS * 3,
    }
    for stage, texts in wordmark_texts.items():
        word_balance = _PigmentBalance(groups, bright, red_pair)
        for index, word in enumerate(texts):
            colors = rng.sample(rng.choice(groups), 3)
            eligible = bright
            if stage == 1:
                # Rotate the dark slot across the words in successive five-word passes.
                prefer_bright = (index + index // len(PRIMARY_WORDS) + 1) % 5 != 0
                colors.sort(key=lambda rgb: (rgb in bright) != prefer_bright)
                eligible = bright if prefer_bright else dark
                colors = colors[:1]
                style = "letters"
                name = f"stage1_{COUNTS['stage1'] - len(texts) + index + 1:04d}"
                strata = {"kind": "stage1", "subset": "1F"}
            else:
                colors = [rgb for rgb in colors if rgb in bright][:2]
                style = WORDMARK_STYLES[index % len(WORDMARK_STYLES)]
                name = f"stage2_wordmark_{index + 1:04d}"
                strata = {"kind": "stage2-wordmark", "layered": False}
            image, mask = _compose(
                paper, _wordmark(word, args.cjk_font, tuple(colors), style, index)
            )
            original = tuple(colors)
            inks = word_balance.choose(original, _ink_areas(image, original), eligible)
            if inks != original:
                image, mask = _compose(
                    paper, _wordmark(word, args.cjk_font, inks, style, index)
                )
            task, receipt = _save(
                root,
                name,
                stage,
                args.dataset_version,
                image,
                _visible_mask(image, paper, mask) if stage == 2 else None,
                {
                    **strata,
                    **_GENERATED_LICENSE,
                    **font_receipt,
                    "family": "wordmark",
                    "text": word,
                    "style": style,
                    "background": "paper",
                    "painted_pigments": inks,
                },
            )
            tasks.append(task)
            provenance.append(receipt)
            word_balance.record(inks, _ink_areas(image, inks))

    procedural_balance = _PigmentBalance(groups, bright, red_pair)
    for index in range(COUNTS["stage2-procedural"]):
        family = params[index % len(params)]
        used = sorted(
            {pigment for kind, _, pigment in _OBJECTS[family] if kind != "clear"}
        )
        rules = _PROCEDURAL_PAINT_BOWLS.get(family, {})
        required = {
            used.index(slot): {palette[bowl - 1] for bowl in bowls}
            for slot, bowls in rules.items()
        }
        for _ in range(48):
            colors = rng.sample(rng.choice(groups), 3)
            colors.sort(key=lambda rgb: rgb not in bright)
            geometry_rng.setstate(rng.getstate())
            image, mask = _compose(paper, _draw_object(family, colors, rng))
            original = tuple(colors[slot] for slot in used)
            inks = procedural_balance.choose(
                original, _ink_areas(image, original), required=required
            )
            if inks != original:
                for slot, rgb in zip(used, inks, strict=True):
                    colors[slot] = rgb
                image, mask = _compose(
                    paper, _draw_object(family, colors, geometry_rng)
                )
            receipt = {
                "kind": "stage2-procedural",
                "family": family,
                "background": "paper",
                "layered": False,
                "painted_pigments": inks,
                **_GENERATED_LICENSE,
            }
            try:
                task, receipt = _save(
                    root,
                    f"stage2_{family}_{index + 1:04d}",
                    2,
                    args.dataset_version,
                    image,
                    mask,
                    receipt,
                )
            except ValueError:
                continue
            tasks.append(task)
            provenance.append(receipt)
            procedural_balance.record(inks, _ink_areas(image, inks))
            break
        else:
            raise ValueError(f"No admissible Stage 2 reference for {family}")

    whitelist = json.loads(args.twemoji_whitelist.read_text(encoding="utf-8"))
    # Interleave themes so a single large category cannot fill the quota first.
    buckets = list(whitelist.items())
    for _, slugs in buckets:
        rng.shuffle(slugs)
        slugs.sort(key=lambda slug: slug not in _TWEMOJI_PAINT_BOWLS)
    admitted = 0
    for entries in itertools.zip_longest(*(slugs for _, slugs in buckets)):
        for (family, _), slug in zip(buckets, entries, strict=True):
            if slug is None:
                continue
            asset = args.twemoji / "assets" / "svg" / f"{slug}.svg"
            try:
                image, mask, mapping = _twemoji(asset, groups, rng, bright, palette)
                task, receipt = _save(
                    root,
                    f"stage2_twemoji_{slug}",
                    2,
                    args.dataset_version,
                    image,
                    mask,
                    _twemoji_receipt(asset, family, mapping),
                )
            except (ValueError, XML.ParseError) as exc:
                if slug in _TWEMOJI_PAINT_BOWLS:
                    raise ValueError(
                        f"Required Twemoji {slug} was rejected: {exc}"
                    ) from exc
                rejected.append({"original_filename": asset.name, "reason": str(exc)})
                continue
            tasks.append(task)
            provenance.append(receipt)
            admitted += 1
            if admitted == COUNTS["stage2-twemoji"]:
                return tasks, provenance, rejected
    raise ValueError(
        f"Twemoji whitelist yielded {admitted} admissible subjects out of 250 required"
    )


def _photos(root: Path, manifest: Path, version: str) -> tuple[list, list]:
    root_photos = manifest.resolve(strict=True).parent
    tasks = _rows(manifest)
    receipts = _rows(root_photos / "stage3-sources-and-licenses.jsonl")
    expected = {task["task_name"] for task in tasks}
    if (
        len(tasks) != COUNTS["stage3"]
        or len(expected) != len(tasks)
        or len(receipts) != len(tasks)
        or {row["task_name"] for row in receipts} != expected
        or Counter(row["v2_category"] for row in receipts) != PHOTO_CATEGORIES
        or sum(row["v2_subtype"] == "single-landmark" for row in receipts) < 105
    ):
        raise ValueError(
            "Stage 3 requires 400 distinct references with source/license receipts"
        )
    receipts = {receipt["task_name"]: receipt for receipt in receipts}
    hashes = set()
    for task in tasks:
        if (
            task.get("dataset_version") != version
            or task.get("stage") != 3
            or task.get("max_steps_per_attempt") != 32
        ):
            raise ValueError(
                f"Stage 3 task has incompatible stage or version: {task['task_name']}"
            )
        reference = Path(task["reference_image"])
        if (
            reference.is_absolute()
            or reference.parts[:1] != ("stage3",)
            or ".." in reference.parts
        ):
            raise ValueError(
                "Stage 3 reference path must stay within the stage3 directory"
            )
        source = (root_photos / reference).resolve(strict=True)
        if not source.is_relative_to(root_photos):
            raise ValueError("Stage 3 PNG is outside its manifest directory")
        checksum = _digest(source)
        if checksum != task["reference_sha256"] or checksum in hashes:
            raise ValueError(
                f"Stage 3 reference hash mismatch or duplicate: {reference}"
            )
        hashes.add(checksum)
        with Image.open(source) as image:
            if image.format != "PNG":
                raise ValueError(f"Stage 3 reference is not a PNG: {reference}")
            metrics = _foreground_stats(image)
        destination = root / reference
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        receipt = receipts[task["task_name"]]
        if receipt.get("license") == "Public domain" and not receipt.get("license_url"):
            receipt.update(
                source_license_url=receipt.get("license_url"),
                license_url=receipt.get("source_url"),
                license_url_kind="Commons file declaration",
            )
        if not receipt.get("license") or not receipt.get("license_url"):
            raise ValueError(
                f"Stage 3 reference has no license declaration: {reference}"
            )
        receipt.update(kind="stage3", stage=3, validation=metrics)

    audit = root / "stage3-audit"
    audit.mkdir()
    review = _rows(root_photos / "stage3-human-review.jsonl")
    reviewed_images = {row["task_name"]: row["reference_sha256"] for row in review}
    if len(review) != len(tasks) or reviewed_images != {
        task["task_name"]: task["reference_sha256"] for task in tasks
    }:
        raise ValueError(
            "Stage 3 review ledger must match every selected task and SHA-256"
        )
    if any(
        row.get("status") != "accepted"
        or not row.get("reviewer")
        or not row.get("reviewed_utc")
        for row in review
    ):
        raise ValueError("Stage 3 requires human approval of all 400 reference images")
    for name in PHOTO_AUDIT:
        shutil.copyfile(root_photos / name, audit / name)
    shutil.copyfile(manifest, audit / "stage3-catalog.jsonl")
    sheets = sorted((root_photos / "contact-sheets").glob("stage3-contact-*.png"))
    if (
        len(sheets) != len(tasks) // 20
        or Counter(row["sheet"] for row in review)
        != {f"contact-sheets/{sheet.name}": 20 for sheet in sheets}
        or len({(row["sheet"], row["slot"]) for row in review}) != len(tasks)
    ):
        raise ValueError("Stage 3 requires twenty review contact sheets")
    (audit / "contact-sheets").mkdir()
    for sheet in sheets:
        shutil.copyfile(sheet, audit / "contact-sheets" / sheet.name)
    if any((root_photos / name).exists() for name in PHOTO_REVIEW_REVISION):
        for name in PHOTO_REVIEW_REVISION:
            shutil.copyfile(root_photos / name, audit / name)
        shutil.copytree(
            root_photos / "review-delta-sheets", audit / "review-delta-sheets"
        )
    retired = root_photos / "stage3-retired-originals.jsonl"
    if retired.exists():
        retired_hashes = {row["previous_original_sha256"] for row in _rows(retired)}
        if retired_hashes.intersection(
            receipt["sha256"] for receipt in receipts.values()
        ):
            raise ValueError("Stage 3 includes previously retired original photos")
        shutil.copyfile(retired, audit / retired.name)
    receipt = root_photos / "human-review-receipt.json"
    if receipt.exists():
        _copy_human_review_receipt(receipt, audit, review)
    return tasks, list(receipts.values())


def _copy_human_review_receipt(path: Path, audit: Path, review: list[dict]) -> None:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    prior_ledger = path.with_name("stage3-human-review-prior.jsonl")
    if _digest(prior_ledger) != receipt["recorded_ledger_sha256"]:
        raise ValueError("Prior Stage 3 review ledger differs from its human receipt")
    prior_rows = _rows(prior_ledger)
    prior = {row["task_name"]: row for row in prior_rows}
    before = Counter(row["status"] for row in prior_rows)
    rejected = set(receipt["rejected_replacements"]) | set(receipt["rejected_retained"])
    if (
        len(prior_rows) != len(prior)
        or len(prior) != len(review)
        or prior.keys() != {row["task_name"] for row in review}
        or before != receipt["counts"]
        or rejected
        != {name for name, row in prior.items() if row["status"] == "rejected"}
    ):
        raise ValueError(
            "Prior Stage 3 human review does not cover the same photo slots"
        )
    for row in review:
        name = row["task_name"]
        old = prior[name]
        changed = old["reference_sha256"] != row["reference_sha256"]
        if changed != (name in rejected) or row["status"] not in {
            "accepted",
            "pending",
        }:
            raise ValueError(
                f"Stage 3 replacements disagree with the human review for {name}"
            )
        if not changed and any(
            row[field] != old[field]
            for field in (
                "status",
                "reviewer",
                "reviewed_utc",
                "notes",
            )
        ):
            raise ValueError(f"Stage 3 lost the human acceptance for {name}")
    for source in (path, prior_ledger):
        shutil.copyfile(source, audit / source.name)


def build(args: argparse.Namespace) -> None:
    """Build and validate assets before atomically installing the catalog directory."""
    palette = _palette(args.palette)
    groups = _pigment_sets(palette)
    bright = {palette[bowl - 1] for bowl in BRIGHT_BOWLS}
    font_receipt = _cjk_font_provenance(args.cjk_font)
    revision = subprocess.check_output(
        ["git", "-C", args.twemoji, "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if revision != TWEMOJI_REVISION:
        raise ValueError(f"Expected Twemoji {TWEMOJI_REVISION}, found {revision}")
    modified_assets = subprocess.check_output(
        [
            "git",
            "-C",
            args.twemoji,
            "status",
            "--porcelain",
            "--",
            "assets/svg",
            "LICENSE-GRAPHICS",
        ],
        text=True,
    ).strip()
    if modified_assets:
        raise ValueError(
            "Twemoji assets and graphic license must match their pinned checkout"
        )
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".robopaint-build-", dir=args.out.parent
    ) as temp:
        root = Path(temp) / args.dataset_version
        root.mkdir()
        tasks, provenance, rejected = _generated(
            root, args, groups, bright, palette, font_receipt
        )
        used_inks = {
            tuple(rgb) for row in provenance for rgb in row["painted_pigments"]
        }
        if len(used_inks) != 9:
            raise ValueError(
                f"Expected all nine non-paper pigments, found {len(used_inks)}"
            )
        mono_inks = [
            tuple(row["painted_pigments"][0])
            for row in provenance
            if len(row["painted_pigments"]) == 1
        ]
        bright_mono = sum(rgb in bright for rgb in mono_inks)
        if bright_mono * 5 < len(mono_inks) * 4:
            raise ValueError(
                "Fewer than 80% of monochrome references use a bright pigment"
            )
        review_status = {}
        if args.stage3_catalog is not None:
            photos, photo_receipts = _photos(
                root, args.stage3_catalog, args.dataset_version
            )
            tasks.extend(photos)
            provenance.extend(photo_receipts)
            review_status = dict(
                Counter(
                    row["status"]
                    for row in _rows(root / "stage3-audit/stage3-human-review.jsonl")
                )
            )
        names = {task["task_name"] for task in tasks}
        hashes = {task["reference_sha256"] for task in tasks}
        if len(names) != len(tasks) or len(hashes) != len(tasks):
            raise ValueError("Duplicate task names or reference SHA-256")
        counts = {
            kind: sum(row["kind"] == kind for row in provenance) for kind in COUNTS
        }
        expected_counts = {**COUNTS}
        if args.stage3_catalog is None:
            expected_counts["stage3"] = 0
        if counts != expected_counts:
            raise ValueError(f"Unexpected dataset counts: {counts}")
        catalog = root / "catalog.jsonl"
        receipts = root / "sources_and_licenses.jsonl"
        _write_rows(catalog, tasks)
        _write_rows(receipts, provenance)
        _write_rows(root / "twemoji_exclusions.jsonl", rejected)
        shutil.copyfile(args.palette, root / "measured_palette.json")
        shutil.copyfile(
            args.twemoji / "LICENSE-GRAPHICS", root / "LICENSE-GRAPHICS.twemoji"
        )
        report = {
            "dataset_version": args.dataset_version,
            "seed": args.seed,
            "twemoji_revision": revision,
            "twemoji_whitelist_sha256": _digest(args.twemoji_whitelist),
            "font_sha256": _digest(args.font),
            **font_receipt,
            "palette_sha256": _digest(args.palette),
            "paper_rgb": PAPER_RGB,
            "pigment_set_count": len(groups),
            "pigment_bowls_used": [
                index for index, rgb in enumerate(palette, 1) if rgb in used_inks
            ],
            "monochrome_references": len(mono_inks),
            "bright_monochrome_references": bright_mono,
            "catalog_sha256": _digest(catalog),
            "sources_and_licenses_sha256": _digest(receipts),
            "counts": counts,
            "stage1_subsets": dict(
                Counter(row["subset"] for row in provenance if row["stage"] == 1)
            ),
            "stage1_1f_families": dict(
                Counter(
                    row["family"] for row in provenance if row.get("subset") == "1F"
                )
            ),
            "stage3_categories": PHOTO_CATEGORIES
            if args.stage3_catalog is not None
            else {},
            "references": len(tasks),
            "subject_masks": sum("subject_mask" in task for task in tasks),
            "twemoji_rejections": len(rejected),
            "asset_set_complete": args.stage3_catalog is not None,
            "stage3_review_status_at_build": review_status,
        }
        (root / "build-report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        root.rename(args.out)
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="New dataset version directory"
    )
    parser.add_argument(
        "--palette", type=Path, required=True, help="Measured UNITY_PALETTE_10 JSON"
    )
    parser.add_argument(
        "--font", type=Path, required=True, help="Path to a bold TrueType font"
    )
    parser.add_argument(
        "--cjk-font",
        type=Path,
        required=True,
        help="Pinned Noto Sans CJK SC Bold OTF from the Sans2.004 release (OFL-1.1)",
    )
    parser.add_argument(
        "--twemoji", type=Path, required=True, help="Pinned Twemoji v14.0.2 checkout"
    )
    parser.add_argument("--twemoji-whitelist", type=Path, default=DEFAULT_WHITELIST)
    parser.add_argument("--seed", type=int, default=107)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--stage3-catalog", type=Path)
    inputs.add_argument(
        "--programmed-only", action="store_true", help="Build a 900-image preview"
    )
    args = parser.parse_args()
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.dataset_version) is None:
        parser.error("--dataset-version must be a portable directory name")
    build(args)


if __name__ == "__main__":
    main()
