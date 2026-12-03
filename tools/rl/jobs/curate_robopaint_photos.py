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

"""Build the 400-photo RoboPaint reference set and its pending review ledger."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps
from scipy.fft import dctn

from robots.rl.envs.robopaint import CANVAS_SIZE
from robots.rl.reward.robopaint_scorer import (
    SIGLIP_REVISION,
    lab_foreground,
    low_frequency_lab,
    non_blank_ratio,
)

QUOTAS = {"landscape": 160, "architecture": 120, "still-life": 120}
MIN_RGB_FOREGROUND = 0.03
MIN_LAB_FOREGROUND = 0.01
MAX_PHASH_DISTANCE = 6
MIN_RISK_PROBABILITY = 0.30
MIN_RISK_MARGIN = 0.08
TOP_RISK_REVIEW_COUNT = 40

_OPEN_LICENSE = re.compile(
    r"(?:CC BY(?:-SA)? [1-4]\.\d|CC0(?: 1\.0)?|Public domain)", re.IGNORECASE
)
_NON_PHOTOGRAPH_CATEGORIES = re.compile(
    r"(?:^|\|)(?:PD-Art\b|Artworks\b|AI[- ]generated\b|"
    r"Computer[- ]generated\b|Digital art\b|Photographs of paintings\b)",
    re.IGNORECASE,
)

_RISK_TEXT = {
    "golden_gate": "a photo of the Golden Gate Bridge in San Francisco",
    "bridge": "a photo of a long suspension bridge crossing open water",
    "pelican": "a photo of a pelican with a long beak and a throat pouch",
    "seabird": "a photo of a seagull or another seabird over the coast",
    "bicycle": "a photo of a bicycle standing on a road",
    "artwork": "a scan or photograph of a painting, drawing or watercolor artwork",
}
_SAFE_TEXT = {
    "landscape": (
        "a photograph of a natural landscape with mountains, a lake or a meadow",
        "a photograph of a broad scenic landscape with skies, rocks and plants",
        "a real photograph of a coast, a desert, a forest or a mountain valley",
    ),
    "architecture": (
        "a photograph of the exterior of a building or a house in daylight",
        "a real photograph of a historic building with a visible facade",
        "a photograph of a tower, a church, a castle or a traditional house",
    ),
    "still-life": (
        "a still life photograph of fruit or vegetables in a bowl on a tabletop",
        "a photograph of flowers arranged in a vase on a table",
        "a real still life photograph of household objects arranged on a surface",
    ),
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _png(image: Image.Image, path: Path) -> None:
    with path.open("xb") as stream:
        image.save(stream, format="PNG", compress_level=3)


def _center_crop(image: Image.Image) -> tuple[Image.Image, tuple[float, ...]]:
    """Resize a centered box whose aspect ratio equals the painting canvas."""
    width, height = image.size
    target_width, target_height = CANVAS_SIZE
    scale = min(width / target_width, height / target_height)
    cut_width = min(float(width), target_width * scale)
    cut_height = min(float(height), target_height * scale)
    left, top = (width - cut_width) / 2, (height - cut_height) / 2
    box = (left, top, left + cut_width, top + cut_height)
    return image.resize(CANVAS_SIZE, Image.Resampling.LANCZOS, box), box


def _phash(image: Image.Image) -> int:
    pixels = np.asarray(
        image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
        dtype=np.float64,
    )
    frequencies = dctn(pixels, norm="ortho")[:8, :8].reshape(-1)
    above_median = frequencies > np.median(frequencies[1:])
    return int.from_bytes(np.packbits(above_median).tobytes(), "big")


def _photo_signatures(original: Image.Image, crop: Image.Image) -> dict[str, int]:
    return {
        "original": _phash(original),
        "original_mirrored": _phash(ImageOps.mirror(original)),
        "crop": _phash(crop),
        "crop_mirrored": _phash(ImageOps.mirror(crop)),
    }


@dataclass(frozen=True)
class _Candidate:
    source: dict[str, Any]
    original: Path
    crop: Path
    crop_box: tuple[float, ...]
    color_management: str
    oriented_size: tuple[int, int]
    signatures: dict[str, int]
    rgb_foreground: float
    lab_foreground: float

    @property
    def category(self) -> str:
        return self.source["category"]


def _read_photo(
    path: Path, *, expected_sha256: str | None = None
) -> tuple[Image.Image, str]:
    raw = path.read_bytes()
    if expected_sha256 is not None and _sha256(raw) != expected_sha256:
        raise ValueError("Original JPEG SHA-256 differs from the prefetch manifest")
    with Image.open(io.BytesIO(raw)) as decoded:
        if decoded.format != "JPEG":
            raise ValueError(f"Expected original JPEG, found {decoded.format!r}")
        image = ImageOps.exif_transpose(decoded)
        profile = decoded.info.get("icc_profile")
    if profile:
        image = ImageCms.profileToProfile(
            image, io.BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB"
        )
        color_management = "converted embedded ICC profile to sRGB"
    else:
        image = image.convert("RGB")
        color_management = "treated untagged RGB as sRGB"
    return image, color_management


def _verified_crops(
    raw_root: Path,
    scratch: Path,
    rows: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
) -> list[_Candidate]:
    crop_root = scratch / "eligible-crops"
    crop_root.mkdir()
    accepted = []
    for source in rows:
        identity = source.get("title") or source.get("path")
        try:
            if source["category"] not in QUOTAS:
                raise ValueError("Unknown photo category")
            license_name = source["license"].strip()
            if not _OPEN_LICENSE.fullmatch(license_name):
                raise ValueError(f"Ineligible source license {license_name!r}")
            if (
                urlsplit(source["source_url"]).hostname != "commons.wikimedia.org"
                or urlsplit(source["original_url"]).hostname != "upload.wikimedia.org"
            ):
                raise ValueError("Expected a Commons file page and original upload URL")
            if license_name.upper().startswith("CC BY") and (
                not source.get("license_url") or not source.get("creator")
            ):
                raise ValueError("Creative Commons attribution is incomplete")
            original_path = (raw_root / source["path"]).resolve(strict=True)
            original_path.relative_to(raw_root)
            image, color_management = _read_photo(
                original_path, expected_sha256=source["sha256"]
            )
            width, height = image.size
            if (
                width < CANVAS_SIZE[0]
                or height < CANVAS_SIZE[1]
                or not 1.15 <= width / height <= 1.9
            ):
                raise ValueError(
                    f"Ineligible oriented original dimensions {image.size}"
                )
            crop, crop_box = _center_crop(image)
            rgb = non_blank_ratio(np.asarray(crop))
            lab = float(np.mean(lab_foreground(low_frequency_lab(crop))))
            if rgb < MIN_RGB_FOREGROUND or lab < MIN_LAB_FOREGROUND:
                raise ValueError(
                    f"Foreground check failed with RGB {rgb:.5f}, LAB {lab:.5f}"
                )
            signatures = _photo_signatures(image, crop)
            crop_path = crop_root / f"{source['sha256']}.png"
            _png(crop, crop_path)
        except (
            OSError,
            TypeError,
            KeyError,
            ValueError,
            ImageCms.PyCMSError,
            Image.DecompressionBombError,
        ) as exc:
            exclusions.append(
                {"photo": identity, "stage": "source_or_crop", "reason": str(exc)}
            )
            continue
        accepted.append(
            _Candidate(
                source,
                original_path,
                crop_path,
                crop_box,
                color_management,
                image.size,
                signatures,
                float(rgb),
                lab,
            )
        )
    return accepted


class _SiglipRiskProbe:
    """Screen photos with text labels fixed independently of the reward score."""

    def __init__(
        self,
        model_path: Path,
        device: str,
        *,
        risk_text: Mapping[str, str] = _RISK_TEXT,
        safe_text: Mapping[str, Sequence[str]] = _SAFE_TEXT,
        category_ignores: Mapping[str, frozenset[str]] | None = None,
        read_original: Callable[[Path], Image.Image] | None = None,
    ) -> None:
        import torch
        from transformers import AutoProcessor, SiglipModel

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Photo risk screening requires an allocated CUDA device")
        self.processor = AutoProcessor.from_pretrained(
            str(model_path), local_files_only=True, use_fast=False
        )
        self.model = (
            SiglipModel.from_pretrained(
                str(model_path), local_files_only=True, dtype=torch.float16
            )
            .to(self.device)
            .eval()
        )
        self.risk_text = risk_text
        self.safe_text = safe_text
        self.category_ignores = category_ignores or {}
        self.read_original = read_original or (lambda path: _read_photo(path)[0])
        labels = list(risk_text.values()) + [
            label for safe in safe_text.values() for label in safe
        ]
        encoded = self.processor(text=labels, padding="max_length", return_tensors="pt")
        self.text_inputs = {
            name: value.to(self.device) for name, value in encoded.items()
        }

    def __call__(self, candidates: list[_Candidate]) -> list[dict[str, Any]]:
        originals = [self.read_original(candidate.original) for candidate in candidates]
        for image in originals:
            image.thumbnail((768, 768), Image.Resampling.LANCZOS)
        with_crops = []
        for candidate in candidates:
            with Image.open(candidate.crop) as image:
                with_crops.append(image.copy())
        pairs = [
            image for pair in zip(originals, with_crops, strict=True) for image in pair
        ]
        image_inputs = self.processor(images=pairs, return_tensors="pt")
        values = image_inputs["pixel_values"].to(self.device, dtype=self.torch.float16)
        with self.torch.inference_mode():
            logits = self.model(
                pixel_values=values, **self.text_inputs
            ).logits_per_image
        scores = logits.float().sigmoid().cpu().numpy()
        expected_shape = (2 * len(candidates), self.text_inputs["input_ids"].shape[0])
        if scores.shape != expected_shape or not np.isfinite(scores).all():
            raise RuntimeError(f"Invalid SigLIP risk scores with shape {scores.shape}")
        return [
            self._risk(
                candidate.category,
                pair_scores,
                risk_text=self.risk_text,
                safe_text=self.safe_text,
                ignored=self.category_ignores.get(candidate.category, frozenset()),
            )
            for candidate, pair_scores in zip(
                candidates, np.split(scores, len(candidates)), strict=True
            )
        ]

    @staticmethod
    def _risk(
        category: str,
        scores: np.ndarray,
        *,
        risk_text: Mapping[str, str] = _RISK_TEXT,
        safe_text: Mapping[str, Sequence[str]] = _SAFE_TEXT,
        ignored: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        per_variant = {}
        keys = tuple(risk_text)
        relevant = [index for index, key in enumerate(keys) if key not in ignored]
        offset = len(keys)
        for candidate_category, prompts in safe_text.items():
            if candidate_category == category:
                break
            offset += len(prompts)
        for label, row in zip(("original", "crop"), scores, strict=True):
            risk_index = max(relevant, key=lambda index: row[index])
            risk = float(row[risk_index])
            category_scores = row[offset : offset + len(safe_text[category])]
            safe = float(np.max(category_scores))
            per_variant[label] = {
                "risk_label": keys[risk_index],
                "risk_probability": risk,
                "risk_probabilities": {
                    key: float(probability)
                    for key, probability in zip(keys, row[: len(keys)], strict=True)
                },
                "category_probability": safe,
                "category_probabilities": {
                    prompt: float(probability)
                    for prompt, probability in zip(
                        safe_text[category], category_scores, strict=True
                    )
                },
                "margin": risk - safe,
                "exclude": risk >= MIN_RISK_PROBABILITY
                and risk - safe >= MIN_RISK_MARGIN,
            }
        return {
            "variants": per_variant,
            "excluded": any(row["exclude"] for row in per_variant.values()),
            "best_margin": max(row["margin"] for row in per_variant.values()),
            "risk_probability": max(
                row["risk_probability"] for row in per_variant.values()
            ),
            "category_probability": min(
                row["category_probability"] for row in per_variant.values()
            ),
        }


def _near_duplicate(
    candidate: _Candidate, selected: list[tuple[_Candidate, dict[str, Any]]]
) -> dict[str, Any] | None:
    for earlier, _risk in selected:
        for source_variant, source_hash in candidate.signatures.items():
            for kept_variant, kept_hash in earlier.signatures.items():
                distance = (source_hash ^ kept_hash).bit_count()
                if distance <= MAX_PHASH_DISTANCE:
                    return {
                        "matched_photo": earlier.source["title"],
                        "matched_sha256": earlier.source["sha256"],
                        "variants": [source_variant, kept_variant],
                        "hamming_distance": distance,
                    }
    return None


def _source_family(row: dict[str, Any]) -> str:
    return unicodedata.normalize("NFKC", row.get("creator") or "").strip().casefold()


def _screen_source_metadata(
    rows: list[dict[str, Any]],
    reserved_families: set[str],
    exclusions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    approved = []
    for row in rows:
        family = _source_family(row)
        categories = row.get("license_metadata", {}).get("Categories", "")
        if (match := _NON_PHOTOGRAPH_CATEGORIES.search(categories)) is not None:
            reason = f"nonphotographic Commons category: {match.group().lstrip('|')}"
        elif family in reserved_families:
            reason = "source creator reserved for independent risk controls"
        else:
            approved.append(row)
            continue
        exclusions.append(
            {
                "photo": row["title"],
                "category": row["category"],
                "stage": "metadata",
                "reason": reason,
            }
        )
    return approved


def _control_families(rows: list[dict[str, Any]]) -> set[str]:
    families: dict[str, str] = {}
    labels: dict[str, set[bool]] = {"calibration": set(), "holdout": set()}
    for row in rows:
        split = row["split"]
        label = row["expected_risk_label"]
        family = _source_family(row)
        if (
            split not in labels
            or not family
            or (label is not None and label not in _RISK_TEXT)
        ):
            raise ValueError(
                "Each control needs a split, creator, and valid risk label"
            )
        if families.setdefault(family, split) != split:
            raise ValueError(
                f"Control creator {row['creator']!r} appears in both splits"
            )
        labels[split].add(label is not None)
    if any(coverage != {False, True} for coverage in labels.values()):
        raise ValueError("Both risk control splits need positive and negative examples")
    return set(families)


def _run_risk_controls(
    root: Path,
    rows: list[dict[str, Any]],
    out: Path,
    probe: _SiglipRiskProbe,
    batch_size: int,
) -> None:
    scratch = out / "risk-controls-scratch"
    scratch.mkdir()
    exclusions: list[dict[str, Any]] = []
    controls = _verified_crops(root, scratch, rows, exclusions)
    if exclusions:
        raise ValueError(
            f"An independent risk control failed source verification: {exclusions}"
        )
    scored_rows = []
    for start in range(0, len(controls), batch_size):
        group = controls[start : start + batch_size]
        for candidate, risk in zip(group, probe(group), strict=True):
            source = candidate.source
            scored_rows.append(
                {
                    **source,
                    "source_family": _source_family(source),
                    "observed_exclusion": risk["excluded"],
                    "expected_exclusion": source["expected_risk_label"] is not None,
                    "best_margin": risk["best_margin"],
                    "risk": risk,
                }
            )
    summary = {}
    for split in ("calibration", "holdout"):
        results = [row for row in scored_rows if row["split"] == split]
        positives = [row for row in results if row["expected_exclusion"]]
        negatives = [row for row in results if not row["expected_exclusion"]]
        ranked_pairs = [
            float(positive["best_margin"] > negative["best_margin"])
            + 0.5 * float(positive["best_margin"] == negative["best_margin"])
            for positive in positives
            for negative in negatives
        ]
        summary[split] = {
            "positive_controls": len(positives),
            "negative_controls": len(negatives),
            "positives_excluded": sum(row["observed_exclusion"] for row in positives),
            "hard_gate_recall": sum(row["observed_exclusion"] for row in positives)
            / len(positives),
            "negatives_excluded": sum(row["observed_exclusion"] for row in negatives),
            "pairwise_risk_ranking_auc": sum(ranked_pairs) / len(ranked_pairs),
            "source_families": sorted({row["source_family"] for row in results}),
        }
    _write_rows(out / "stage3-risk-controls.jsonl", scored_rows)
    _write_json(
        out / "stage3-risk-control-summary.json",
        {
            "thresholds_fixed_before_control_scoring": True,
            "minimum_risk_probability": MIN_RISK_PROBABILITY,
            "minimum_risk_margin": MIN_RISK_MARGIN,
            "model_revision": SIGLIP_REVISION,
            "family_key": "NFKC and casefold of Commons creator attribution",
            "controls": summary,
        },
    )

    print(f"Independent SigLIP risk controls: {summary}", flush=True)


def _select(
    candidates: list[_Candidate],
    risks: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
) -> list[tuple[_Candidate, dict[str, Any]]]:
    selected: list[tuple[_Candidate, dict[str, Any]]] = []
    counts: Counter[str] = Counter()
    eligible = sorted(
        zip(candidates, risks, strict=True),
        key=lambda pair: (
            pair[1]["best_margin"],
            -pair[1]["category_probability"],
            pair[1]["risk_probability"],
            pair[0].source["sha256"],
        ),
    )
    for candidate, risk in eligible:
        identity = {"photo": candidate.source["title"], "category": candidate.category}
        if risk["excluded"]:
            exclusions.append(
                {
                    **identity,
                    "stage": "siglip",
                    "reason": "overlap risk",
                    "siglip": risk,
                }
            )
            continue
        near = _near_duplicate(candidate, selected)
        if near is not None:
            exclusions.append(
                {**identity, "stage": "phash", "reason": "near duplicate", **near}
            )
            continue
        if counts[candidate.category] >= QUOTAS[candidate.category]:
            exclusions.append(
                {**identity, "stage": "quota", "reason": "category quota filled"}
            )
            continue
        selected.append((candidate, risk))
        counts[candidate.category] += 1
    return selected


def _contact_sheets(
    out: Path,
    selected: list[dict[str, Any]],
    *,
    fixed_order: bool = False,
    replacements: frozenset[str] = frozenset(),
) -> None:
    contact_root = out / "contact-sheets"
    contact_root.mkdir()
    ledger = []
    columns, rows = 4, 5
    thumb_width, thumb_height = 255, 181
    margin, label_height = 12, 25
    sheetsize = columns * rows
    font = ImageFont.load_default(size=14)
    risk_order = sorted(
        selected,
        key=lambda row: (-row["siglip_risk_probe"]["best_margin"], row["task_name"]),
    )
    ranks = {row["task_name"]: rank for rank, row in enumerate(risk_order, 1)}
    ordered = selected if fixed_order else risk_order
    for start in range(0, len(ordered), sheetsize):
        sheet = Image.new(
            "RGB",
            (
                columns * (thumb_width + margin) + margin,
                rows * (thumb_height + label_height + margin) + margin,
            ),
            (246, 247, 248),
        )
        draw = ImageDraw.Draw(sheet)
        name = f"stage3-contact-{start // sheetsize + 1:02d}.png"
        for offset, row in enumerate(ordered[start : start + sheetsize]):
            y_index, x_index = divmod(offset, columns)
            x = margin + x_index * (thumb_width + margin)
            y = margin + y_index * (thumb_height + label_height + margin)
            task_name = row["task_name"]
            risk_rank = ranks[task_name]
            targeted = risk_rank <= TOP_RISK_REVIEW_COUNT
            replaced = task_name in replacements
            with Image.open(out / row["reference_image"]) as image:
                thumb = ImageOps.contain(
                    image, (thumb_width, thumb_height), Image.Resampling.LANCZOS
                )
            sheet.paste(thumb, (x + (thumb_width - thumb.width) // 2, y))
            if targeted or replaced:
                draw.rectangle(
                    (x - 2, y - 2, x + thumb_width + 1, y + thumb_height + 1),
                    outline=(24, 102, 179) if replaced else (170, 95, 10),
                    width=2,
                )
            label = (
                f"{start // sheetsize + 1:02d}-{offset + 1:02d}  {task_name}"
                if fixed_order
                else f"{task_name}  #{risk_rank:03d}"
            )
            draw.text(
                (x, y + thumb_height + 4),
                label,
                (18, 22, 26),
                font=font,
            )
            ledger.append(
                {
                    "task_name": row["task_name"],
                    "reference_image": row["reference_image"],
                    "reference_sha256": row["reference_sha256"],
                    "sheet": f"contact-sheets/{name}",
                    "slot": offset + 1,
                    "risk_rank": risk_rank,
                    "siglip_risk_margin": row["siglip_risk_probe"]["best_margin"],
                    "targeted_review": targeted,
                    "status": "pending",
                    "reviewer": None,
                    "reviewed_utc": None,
                    "notes": None,
                }
            )
        _png(sheet, contact_root / name)
    _write_rows(out / "stage3-human-review.jsonl", ledger)


def _source_receipt(
    candidate: _Candidate, task: dict[str, Any], risk: dict[str, Any]
) -> dict[str, Any]:
    return {
        **candidate.source,
        "task_name": task["task_name"],
        "reference_image": task["reference_image"],
        "reference_sha256": task["reference_sha256"],
        "derivative_license": candidate.source["license"],
        "oriented_original_dimensions": candidate.oriented_size,
        "crop_box_xyxy": candidate.crop_box,
        "transformations": [
            "applied EXIF orientation",
            candidate.color_management,
            "center crop at canvas aspect ratio",
            "Lanczos resize to 1024x725",
            "PNG encoding",
        ],
        "phash": {
            name: f"{value:016x}" for name, value in candidate.signatures.items()
        },
        "rgb_non_blank_ratio": candidate.rgb_foreground,
        "lab_foreground_ratio": candidate.lab_foreground,
        "siglip_risk_probe": risk,
    }


def _publish(
    out: Path, dataset_version: str, selected: list[tuple[_Candidate, dict[str, Any]]]
) -> None:
    reference_root = out / "stage3"
    reference_root.mkdir()
    counts: Counter[str] = Counter()
    catalog, sources = [], []
    for candidate, risk in sorted(
        selected, key=lambda item: (item[0].category, item[0].source["sha256"])
    ):
        counts[candidate.category] += 1
        name = f"stage3_{candidate.category.replace('-', '_')}_{counts[candidate.category]:04d}"
        reference = reference_root / f"{name}.png"
        crop = candidate.crop.read_bytes()
        reference.write_bytes(crop)
        task = {
            "environment": "robopaint",
            "task_name": name,
            "goal": "Reproduce the provided reference image.",
            "stage": 3,
            "seed": 107,
            "dataset_version": dataset_version,
            "reference_image": f"stage3/{reference.name}",
            "reference_sha256": _sha256(crop),
            "max_attempts": 1,
            "max_steps_per_attempt": 32,
        }
        catalog.append(task)
        sources.append(_source_receipt(candidate, task, risk))
    _write_rows(out / "stage3-catalog.jsonl", catalog)
    _write_rows(out / "stage3-sources-and-licenses.jsonl", sources)
    _contact_sheets(out, sources)


def main() -> None:
    """Curate locally archived Commons originals with a dedicated GPU risk probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--siglip-model", type=Path, required=True)
    parser.add_argument("--risk-controls-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.dataset_version.strip():
        parser.error("--dataset-version must be nonempty")

    raw_root = args.raw_root.resolve(strict=True)
    source = _rows(raw_root / "originals.jsonl")
    controls_root = args.risk_controls_root
    controls = []
    reserved_families: set[str] = set()
    if controls_root is not None:
        controls_root = controls_root.resolve(strict=True)
        controls = _rows(controls_root / "controls.jsonl")
        reserved_families = _control_families(controls)
    args.out.mkdir(parents=True)
    for name in ("queries.jsonl", "exclusions.jsonl"):
        source_log = raw_root / name
        if source_log.is_file():
            (args.out / f"prefetch-{name}").write_bytes(source_log.read_bytes())

    exclusions: list[dict[str, Any]] = []
    approved = _screen_source_metadata(source, reserved_families, exclusions)
    candidates = _verified_crops(raw_root, args.out, approved, exclusions)
    counts = Counter(candidate.category for candidate in candidates)
    print(f"Eligible originals and aspect-preserving crops: {dict(counts)}", flush=True)
    if any(counts[category] < quota for category, quota in QUOTAS.items()):
        _write_rows(args.out / "stage3-exclusions.jsonl", exclusions)
        raise SystemExit(
            f"Too few source photos after verification and crop: {dict(counts)}"
        )

    probe = _SiglipRiskProbe(args.siglip_model, args.device)
    if controls_root is not None:
        _run_risk_controls(controls_root, controls, args.out, probe, args.batch_size)
    risks = []
    for start in range(0, len(candidates), args.batch_size):
        risks.extend(probe(candidates[start : start + args.batch_size]))
        if start == 0 or len(risks) % 60 == 0 or len(risks) == len(candidates):
            print(
                f"SigLIP screened {len(risks)}/{len(candidates)} originals and crops",
                flush=True,
            )

    _write_rows(
        args.out / "stage3-siglip-risk.jsonl",
        [
            {
                "risk_rank": rank,
                "photo": candidate.source["title"],
                "category": candidate.category,
                "original_sha256": candidate.source["sha256"],
                **risk,
            }
            for rank, (candidate, risk) in enumerate(
                sorted(
                    zip(candidates, risks, strict=True),
                    key=lambda pair: (
                        -pair[1]["best_margin"],
                        pair[0].source["sha256"],
                    ),
                ),
                start=1,
            )
        ],
    )
    selected = _select(candidates, risks, exclusions)
    _write_rows(args.out / "stage3-exclusions.jsonl", exclusions)
    selected_counts = Counter(candidate.category for candidate, _risk in selected)
    _write_json(
        args.out / "stage3-screening-summary.json",
        {
            "input_photos": len(source),
            "eligible_crops": dict(counts),
            "selected": dict(selected_counts),
            "exclusions": dict(Counter(row["stage"] for row in exclusions)),
            "phash_distance_inclusive": MAX_PHASH_DISTANCE,
            "siglip_risk_probability_minimum": MIN_RISK_PROBABILITY,
            "siglip_risk_margin_minimum": MIN_RISK_MARGIN,
            "siglip_model": str(args.siglip_model.resolve()),
            "siglip_revision": SIGLIP_REVISION,
            "siglip_original_preprocessing": "Aspect-preserving Lanczos thumbnail up to 768x768, then the model image processor",
            "risk_margin": "Maximum across original and crop of max risk sigmoid score minus max own-category sigmoid score",
            "selection_order": "Increasing risk margin, decreasing category score, then original SHA-256",
            "review_order": "Decreasing risk margin, then task name; review all photos",
            "targeted_review_count": TOP_RISK_REVIEW_COUNT,
            "risk_text": _RISK_TEXT,
            "category_text": _SAFE_TEXT,
            "independent_risk_controls": len(controls),
            "review_status": "pending",
            "reviewed_photos": 0,
        },
    )
    if dict(selected_counts) != QUOTAS:
        raise SystemExit(
            f"Too few eligible photos after risk and duplicate screening: {dict(selected_counts)}"
        )
    _publish(args.out, args.dataset_version, selected)
    print(
        f"Draft references ready for human review: {dict(selected_counts)}", flush=True
    )


if __name__ == "__main__":
    main()
