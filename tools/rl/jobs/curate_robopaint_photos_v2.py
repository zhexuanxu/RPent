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

"""Prepare, rank, and assemble the RoboPaint v2 Stage 3 review set."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from itertools import combinations, product
from pathlib import Path
from typing import TypeVar
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image, ImageCms, ImageOps

from robots.rl.envs.robopaint import CANVAS_SIZE
from robots.rl.reward.robopaint_config import _SIGLIP_HASHES, model_file_hashes
from robots.rl.reward.robopaint_scorer import (
    PAPER_RGB,
    SIGLIP_REVISION,
    lab_foreground,
    low_frequency_lab,
    non_blank_ratio,
)
from tools.rl.jobs.curate_robopaint_photos import (
    _OPEN_LICENSE,
    _RISK_TEXT,
    _SAFE_TEXT,
    MIN_LAB_FOREGROUND,
    MIN_RGB_FOREGROUND,
    MIN_RISK_MARGIN,
    MIN_RISK_PROBABILITY,
    _Candidate,
    _center_crop,
    _photo_signatures,
    _png,
    _publish,
    _rows,
    _SiglipRiskProbe,
    _write_json,
    _write_rows,
)

VERSION = "robopaint-20261202-v2"
QUOTAS = {"A": 140, "B": 140, "C": 120}
PHASH_MIN = 12
MIN_SINGLE_LANDMARK = 105
MAX_ART_INTRINSIC = 28

_SUBTYPES = {
    "art": {"art": "A"},
    "architecture": {"single-landmark": "B", "skyline": "B"},
    "landscape": {"nature": "C"},
    "still-life": {"still-life": "C"},
}
_RISK_V2 = {
    **_RISK_TEXT,
    "any_bridge": "a bridge or footbridge crossing a river, road, or valley",
    "any_bird": "one or more birds with wings, feathers and a beak",
    "any_bicycle": "a bicycle, cycling, or bike wheels on the ground",
    "vehicle": "a car, automobile, or motor vehicle in the scene",
    "watermark": "an image with a stock photo watermark or copyright logo",
}
_SAFE_V2 = {
    **_SAFE_TEXT,
    "art": (
        "a famous oil painting with large bold areas of color and clear forms",
        "a colorful graphic print, woodblock print, or stylized landscape artwork",
        "a painting of an easily recognized landscape, still life, or single subject",
    ),
}
_IGNORED = {
    category: frozenset({"artwork"} if category == "art" else {"vehicle"})
    for category in _SAFE_V2
}
_FORBIDDEN = re.compile(
    r"(?<!\w)(?:golden gate(?: bridge)?|bridges?|footbridges?|viaducts?|birds?|birdlife|"
    r"pelicans?|gulls?|seagulls?|pigeons?|sparrows?|swans?|cranes?|eagles?|"
    r"bicycles?|bicycling|cycl(?:ist|ing)s?|bikes?|ponts?|puentes?|pontes?|br[üu]cken?|"
    r"v[ée]los?|bicicletas?|biciclette?|fahrrad|pel[íi]canos?|p[ée]licans?|"
    r"oiseaux?|p[áa]jaros?|p[áa]ssaros?|uccelli|v[öo]gel|aves?|bruggen?|мост(?:а|ы)?|птиц[аы]?|велосипед)(?!\w)"
    r"|金门大桥|金門大橋|金門橋|金门桥|桥|橋|鸟|鳥|鵜鶘|鹈鹕|自行车|自行車|"
    r"单车|單車|脚踏车|腳踏車|自転車|ペリカン|ゴールデンゲートブリッジ|비둘기|자전거|펠리컨|교량|금문교"
)
_ART_VEHICLE = re.compile(
    r"\b(?:automobiles?|motorcars?|cars?|carriages?|vehicles?)\b|汽車|汽车"
)
_NEST_BUILDING = re.compile(
    r"\bbird(?:['’]s|s)?[- ]nest\b|鸟巢|鳥巢|p[áa]jaros?\s*[- ]?nido|nido\s+de\s+aves?"
)
_PUBLIC_SOURCES = {
    "commons.wikimedia.org": {"upload.wikimedia.org"},
    "www.artic.edu": {"www.artic.edu", "api.artic.edu"},
    "artic.edu": {"www.artic.edu", "api.artic.edu"},
    "www.metmuseum.org": {"collectionapi.metmuseum.org", "images.metmuseum.org"},
    "www.nga.gov": {"www.nga.gov", "api.nga.gov", "images.nga.gov", "media.nga.gov"},
    "www.rijksmuseum.nl": {"lh3.googleusercontent.com", "www.rijksmuseum.nl"},
    "www.clevelandart.org": {"openaccess-cdn.clevelandart.org"},
    "clevelandart.org": {"openaccess-cdn.clevelandart.org"},
    "www.getty.edu": {"media.getty.edu"},
}

_T = TypeVar("_T")


def _batches(items: Sequence[_T], size: int) -> Iterator[Sequence[_T]]:
    for position in range(0, len(items), size):
        yield items[position : position + size]


def _normalized(value: object) -> str:
    return unicodedata.normalize("NFKC", unquote(str(value))).casefold()


def _source_url(value: str) -> str:
    return _normalized(value).split("#", 1)[0].replace("_", " ").rstrip("/")


def _visible_metadata(row: dict) -> str:
    fields = (
        "title",
        "description",
        "categories",
        "commons_categories",
        "subject",
        "subject_label",
        "scope",
        "alt",
        "source_title",
        "source_description",
    )
    stored = row.get("license_metadata", {})
    values = [row.get(field, "") for field in fields]
    if isinstance(stored, dict):
        values.extend(
            stored.get(field, "")
            for field in ("ImageDescription", "ObjectName", "Categories")
        )
    text = " ".join(map(_normalized, values))
    text = text.replace("_", " ").replace("–", "-")
    if row.get("category") == "architecture":
        title = _normalized(row.get("title")).replace("_", " ")
        official_nest = row.get("eval_anchor") == "bird-nest" or (
            "beijing" in title or "北京" in title or "national stadium" in title
        )
        if official_nest:
            text = _NEST_BUILDING.sub("national stadium", text)
        if row.get("subject") == "yellow-crane-tower":
            text = re.sub(r"\byellow[ -]crane[ -]tower\b", "historic tower", text)
    return text


def _canonical_license(row: dict) -> None:
    if row.get("license_url", "") is None:
        row["license_url"] = ""
    url = row.get("license_url", "").strip()
    if url.startswith("//creativecommons.org/"):
        row["license_url"] = f"https:{url}"
    elif url.startswith("http://creativecommons.org/"):
        row["license_url"] = url.replace("http://", "https://", 1)
    elif not url and urlsplit(row["source_url"]).hostname == "commons.wikimedia.org":
        if row.get("license") == "Public domain":
            row["license_url"] = row["source_url"]
        elif row.get("license") in {"CC0", "CC0 1.0"}:
            row["license_url"] = "https://creativecommons.org/publicdomain/zero/1.0/"


def _metadata(row: dict) -> None:
    for required in (
        "title",
        "creator",
        "subject",
        "license",
        "license_url",
        "source_url",
        "original_url",
    ):
        if not isinstance(row.get(required), str) or not row[required].strip():
            raise ValueError(f"Missing source attribution field {required}")
    category = row["category"]
    if _SUBTYPES.get(category, {}).get(row["v2_subtype"]) != row["v2_category"]:
        raise ValueError("Incompatible v2 category and subtype")
    if not _OPEN_LICENSE.fullmatch(row["license"].strip()):
        raise ValueError("Source license is outside the allowed open licenses")
    urls = [urlsplit(row[key]) for key in ("source_url", "original_url", "license_url")]
    source, original, license_url = urls
    if any(url.scheme != "https" or url.username or not url.hostname for url in urls):
        raise ValueError("Source, original and license require valid HTTPS URLs")
    native = urlsplit(row.get("native_source_url", ""))
    is_commons_rendition = (
        category == "art"
        and source.hostname == "commons.wikimedia.org"
        and original.hostname == "thumb.wikimedia.org"
        and original.path.startswith("/wikipedia/commons/thumb/")
        and native.scheme == "https"
        and native.hostname == "upload.wikimedia.org"
    )
    if (
        original.hostname not in _PUBLIC_SOURCES.get(source.hostname, set())
        and not is_commons_rendition
    ):
        raise ValueError(
            f"Unknown source or original image host: {source.hostname}, {original.hostname}"
        )
    museum_still_life = category == "still-life" and row["license"] in {
        "CC0",
        "CC0 1.0",
        "Public domain",
    }
    if (
        category != "art"
        and source.hostname != "commons.wikimedia.org"
        and not museum_still_life
    ):
        raise ValueError(
            "Photos require Commons originals or public-domain museum still-life receipts"
        )
    if (
        row["license"].upper().startswith("CC BY")
        and license_url.hostname != "creativecommons.org"
    ):
        raise ValueError(
            "A CC BY or CC BY-SA source requires its Creative Commons license URL"
        )
    text = _visible_metadata(row)
    forbidden = _FORBIDDEN.search(text) or (
        category == "art" and _ART_VEHICLE.search(text)
    )
    if forbidden:
        raise ValueError(
            f"Excluded subject in descriptive metadata: {forbidden.group()}"
        )


def _read_original(data: bytes) -> tuple[Image.Image, str]:
    with Image.open(io.BytesIO(data)) as decoded:
        if (
            decoded.format not in {"JPEG", "PNG", "TIFF", "WEBP"}
            or getattr(decoded, "n_frames", 1) != 1
        ):
            raise ValueError(f"Unsupported original format {decoded.format}")
        image = ImageOps.exif_transpose(decoded)
        profile = decoded.info.get("icc_profile")
        description = "untagged image converted to sRGB"
        if "A" in image.getbands() or "transparency" in decoded.info:
            raise ValueError(
                "Transparent originals are outside the Stage 3 photo and artwork specification"
            )
        if profile:
            image = ImageCms.profileToProfile(
                image,
                io.BytesIO(profile),
                ImageCms.createProfile("sRGB"),
                outputMode="RGB",
            )
            return image, "converted embedded ICC profile to sRGB"
        return image.convert("RGB"), description


def _transform(
    image: Image.Image, category: str
) -> tuple[Image.Image, tuple[float, ...], str]:
    width, height = image.size
    target_width, target_height = CANVAS_SIZE
    if (
        width >= target_width
        and height >= target_height
        and 1.15 <= width / height <= 1.90
    ):
        crop, box = _center_crop(image)
        return crop, box, "center-crop"
    if category == "art" and height >= target_height and width / height <= 1.15:
        rendered_width = round(width * target_height / height)
        if target_width / 2 <= rendered_width <= target_width:
            reference = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
            resized = image.resize(
                (rendered_width, target_height), Image.Resampling.LANCZOS
            )
            reference.paste(resized, ((target_width - rendered_width) // 2, 0))
            return reference, (0.0, 0.0, float(width), float(height)), "art-letterbox"
    raise ValueError(
        f"Ineligible {category} oriented original dimension {width}×{height}"
    )


def _prepare_reference(
    image: Image.Image, row: dict
) -> tuple[Image.Image, tuple[float, ...], str]:
    box = row.get("art_content_box_xyxy")
    if box is None:
        return _transform(image, row["category"])
    note = row.get("art_margins_note")
    if (
        row["category"] != "art"
        or not isinstance(note, str)
        or not note.strip()
        or not isinstance(box, (tuple, list))
        or len(box) != 4
        or any(type(value) is not int for value in box)
    ):
        raise ValueError("Art margin removal requires a reviewed integer content box")
    left, top, right, bottom = box
    width, height = image.size
    if (
        not (0 <= left < right <= width and 0 <= top < bottom <= height)
        or max(left, width - right) > 0.12 * width
        or max(top, height - bottom) > 0.12 * height
        or (right - left) * (bottom - top) < 0.70 * width * height
    ):
        raise ValueError("Reviewed art content box removes more than the scan margins")
    crop, inner, mode = _transform(image.crop(box), "art")
    x1, y1, x2, y2 = inner
    return crop, (x1 + left, y1 + top, x2 + left, y2 + top), f"art-margin-trim/{mode}"


def _quality(crop: Image.Image, *, checked_studio_background: bool = False) -> None:
    lightness = np.asarray(crop.convert("L"))
    if np.percentile(lightness, 75) < 58 or np.mean(lightness < 30) > 0.62:
        raise ValueError("Reference is too dark")
    for side in (
        lightness,
        lightness[::-1],
        lightness.T,
        lightness.T[::-1],
    ):
        for extreme in (side < 9, side > 252):
            if np.mean(extreme[:5]) <= 0.99:
                continue
            # In a verified plain studio backdrop, the object can enter the
            # inner strip while most of the edge remains the same backdrop.
            if checked_studio_background and np.mean(extreme[5:40]) >= 0.90:
                continue
            raise ValueError("Reference has a flat extreme scan border")


def _min_distance(first: Iterable[int], second: Iterable[int]) -> int:
    return min((a ^ b).bit_count() for a, b in product(first, second))


def _signatures(row: dict) -> dict[str, int]:
    return {name: int(value, 16) for name, value in row["phash"].items()}


def _prepare(
    out: Path, manifests: list[Path], prior_path: Path, sources_root: Path | None = None
) -> None:
    prior = _rows(prior_path)
    old_hashes = {row[key] for row in prior for key in ("sha256", "reference_sha256")}
    old_urls = {
        _source_url(row[key]) for row in prior for key in ("source_url", "original_url")
    }
    old_signatures = {
        row["sha256"]: _signatures(row) for row in prior if row.get("phash")
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "original-thumbnails").mkdir()
    (out / "references").mkdir()
    selected, excluded, seen = [], [], set()
    for manifest in manifests:
        for raw in _rows(manifest):
            row = dict(raw)
            row.setdefault("subject", row.get("title"))
            if row.get("category") == "art":
                row.update(v2_category="A", v2_subtype="art")
            try:
                _canonical_license(row)
                _metadata(row)
                digest = row["sha256"]
                if digest in old_hashes or any(
                    _source_url(row[key]) in old_urls
                    for key in ("source_url", "original_url")
                ):
                    raise ValueError("Reused historical Stage 3 source")
                if digest in seen:
                    raise ValueError("Duplicate source bytes in the new input pool")
                base = (sources_root or manifest.parent).resolve()
                path = (
                    row.get("original_relative_path", row["path"])
                    if sources_root
                    else row["path"]
                )
                original_path = (base / path).resolve()
                if (
                    sources_root is None
                    and not original_path.exists()
                    and row["category"] == "art"
                ):
                    base = base.parent
                    original_path = (base / row["path"]).resolve()
                original_path.relative_to(base)
                data = original_path.read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("Original SHA-256 mismatch")
                image, color_management = _read_original(data)
                crop, box, mode = _prepare_reference(image, row)
                _quality(
                    crop,
                    checked_studio_background=(
                        row["category"] == "still-life"
                        and row.get("studio_background_visual_check") is True
                    ),
                )
                rgb = non_blank_ratio(np.asarray(crop))
                lab = float(lab_foreground(low_frequency_lab(crop)).mean())
                if rgb < MIN_RGB_FOREGROUND or lab < MIN_LAB_FOREGROUND:
                    raise ValueError(
                        f"Foreground below threshold: RGB {rgb:.5f}, LAB {lab:.5f}"
                    )
                signatures = _photo_signatures(image, crop)
                if any(
                    _min_distance(signatures.values(), previous.values()) <= 6
                    for previous in old_signatures.values()
                ):
                    raise ValueError("Near-identical to a historical Stage 3 source")
                row["oriented_original_dimensions"] = image.size
                image.thumbnail((768, 768), Image.Resampling.LANCZOS)
                thumbnail = out / "original-thumbnails" / f"{digest}.png"
                ref = out / "references" / thumbnail.name
                _png(image, thumbnail)
                _png(crop, ref)
                row.update(
                    color_management=color_management,
                    crop_box_xyxy=box,
                    preparation_mode=mode,
                    rgb_non_blank_ratio=float(rgb),
                    lab_foreground_ratio=lab,
                    phash={key: f"{value:016x}" for key, value in signatures.items()},
                    reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
                )
                selected.append(row)
                seen.add(digest)
            except (
                KeyError,
                TypeError,
                OSError,
                ValueError,
                Image.DecompressionBombError,
                ImageCms.PyCMSError,
            ) as error:
                excluded.append(
                    {
                        "title": row.get("title"),
                        "sha256": row.get("sha256"),
                        "reason": str(error),
                    }
                )
    _write_rows(out / "prepared.jsonl", selected)
    _write_rows(out / "preparation-exclusions.jsonl", excluded)
    print(Counter(row["v2_subtype"] for row in selected), flush=True)


def _candidate(prepared: Path, row: dict) -> _Candidate:
    name = f"{row['sha256']}.png"
    return _Candidate(
        row,
        prepared / "original-thumbnails" / name,
        prepared / "references" / name,
        tuple(row["crop_box_xyxy"]),
        row["color_management"],
        tuple(row["oriented_original_dimensions"]),
        _signatures(row),
        row["rgb_non_blank_ratio"],
        row["lab_foreground_ratio"],
    )


def _read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _rank(
    prepared: Path, output: Path, model: Path, device: str, batch_size: int
) -> None:
    if batch_size < 1:
        raise ValueError("SigLIP batch size must be positive")
    if model_file_hashes(model) != _SIGLIP_HASHES:
        raise ValueError("SigLIP files differ from the frozen production model")
    rows = _rows(prepared / "prepared.jsonl")
    probe = _SiglipRiskProbe(
        model,
        device,
        risk_text=_RISK_V2,
        safe_text=_SAFE_V2,
        category_ignores=_IGNORED,
        read_original=_read_rgb,
    )
    with output.open("x", encoding="utf-8") as stream:
        for batch in _batches(rows, batch_size):
            candidates = [_candidate(prepared, row) for row in batch]
            for row, risk in zip(batch, probe(candidates), strict=True):
                stream.write(
                    json.dumps(
                        {
                            "sha256": row["sha256"],
                            "reference_sha256": row["reference_sha256"],
                            "siglip_revision": SIGLIP_REVISION,
                            "risk": risk,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            stream.flush()


def _select(
    candidates: list[tuple[_Candidate, dict]],
) -> tuple[list[tuple[_Candidate, dict]], list[dict]]:
    ordered = sorted(
        candidates,
        key=lambda item: (
            not bool(item[0].source.get("eval_anchor")),
            item[0].source["v2_category"] != "A",
            item[0].source.get("v2_subtype") == "skyline",
            not bool(item[0].source.get("preferred")),
            item[1]["best_margin"],
            -item[1]["category_probability"],
            item[0].source["sha256"],
        ),
    )
    selected, excluded = [], []
    categories, subtypes, subjects, anchors, art_modes = (Counter() for _ in range(5))
    for candidate, risk in ordered:
        row = candidate.source
        category, subtype, subject = (
            row[key] for key in ("v2_category", "v2_subtype", "subject")
        )
        anchor, mode = row.get("eval_anchor"), row["preparation_mode"]
        reason = None
        if risk["excluded"]:
            reason = "SigLIP exclusion threshold"
        elif categories[category] >= QUOTAS[category]:
            reason = "Category quota filled"
        elif (
            subtype == "skyline"
            and subtypes[subtype] >= QUOTAS["B"] - MIN_SINGLE_LANDMARK
        ):
            reason = "Skyline exception quota filled"
        elif category == "B" and subjects[subject] >= 2:
            reason = "Two distinct views already selected for this landmark"
        elif mode == "art-letterbox" and art_modes[mode] >= MAX_ART_INTRINSIC:
            reason = "Letterboxed artwork quota filled"
        elif anchor and anchors[anchor] >= 1:
            reason = "Required subject already represented"
        else:
            duplicate = next(
                (
                    earlier
                    for earlier, _ in selected
                    if _min_distance(
                        candidate.signatures.values(), earlier.signatures.values()
                    )
                    < PHASH_MIN
                ),
                None,
            )
            if duplicate is not None:
                reason = (
                    f"Cross-reference pHash < {PHASH_MIN}: {duplicate.source['title']}"
                )
        if reason:
            excluded.append(
                {"title": row["title"], "sha256": row["sha256"], "reason": reason}
            )
            continue
        selected.append((candidate, risk))
        categories[category] += 1
        subtypes[subtype] += 1
        subjects[subject] += 1
        art_modes[mode] += 1
        if anchor:
            anchors[anchor] += 1
    print(
        f"Selected {dict(categories)}; subtype totals {dict(subtypes)}; evaluation anchors {dict(anchors)}",
        flush=True,
    )
    return selected, excluded


def _review(
    prepared_dirs: list[Path],
    rankings: list[Path],
    out: Path,
    stage12_links: list[str],
    visually_screened: list[Path],
) -> None:
    accepted = {row["sha256"]: row for path in visually_screened for row in _rows(path)}
    ranked = {}
    for ranking in rankings:
        for row in _rows(ranking):
            if row["siglip_revision"] != SIGLIP_REVISION:
                raise ValueError(f"Ranking uses a different model revision: {ranking}")
            ranked[(row["sha256"], row["reference_sha256"])] = row["risk"]
    candidates, exclusions, seen = [], [], set()
    for prepared in prepared_dirs:
        exclusions.extend(_rows(prepared / "preparation-exclusions.jsonl"))
        for row in _rows(prepared / "prepared.jsonl"):
            if row["sha256"] in seen:
                continue
            if visually_screened and row["sha256"] not in accepted:
                continue
            if row["sha256"] in accepted:
                for key in ("subject", "preferred", "eval_anchor"):
                    if key in accepted[row["sha256"]]:
                        row[key] = accepted[row["sha256"]][key]
            try:
                _metadata(row)
            except ValueError as error:
                exclusions.append(
                    {
                        "title": row["title"],
                        "sha256": row["sha256"],
                        "reason": str(error),
                    }
                )
                continue
            candidate = _candidate(prepared, row)
            actual = hashlib.sha256(candidate.crop.read_bytes()).hexdigest()
            if actual != row["reference_sha256"]:
                raise ValueError(
                    f"Reference digest differs from preparation: {candidate.crop}"
                )
            candidates.append((candidate, ranked[(row["sha256"], actual)]))
            seen.add(row["sha256"])
    selected, rejected = _select(candidates)
    counts = Counter(candidate.source["v2_category"] for candidate, _ in selected)
    subtypes = Counter(candidate.source["v2_subtype"] for candidate, _ in selected)
    if counts != QUOTAS or subtypes["single-landmark"] < MIN_SINGLE_LANDMARK:
        rejected_counts = Counter(row["reason"].split(":", 1)[0] for row in rejected)
        raise ValueError(
            f"Not enough screened Stage 3 references: {dict(counts)}; {dict(rejected_counts)}"
        )
    anchors = {candidate.source.get("eval_anchor") for candidate, _ in selected}
    missing_anchors = {"starry-night", "bird-nest", "spring-bamboo"} - anchors
    if missing_anchors:
        raise ValueError(
            f"Stage 3 is missing evaluation subjects: {sorted(missing_anchors)}"
        )
    out.mkdir(parents=True, exist_ok=True)
    _publish(out, VERSION, selected)
    source_path = out / "stage3-sources-and-licenses.jsonl"
    sources = _rows(source_path)
    source_path.unlink()
    for row in sources:
        if row["preparation_mode"] == "art-letterbox":
            row["transformations"][2:4] = [
                "Lanczos resize to 725px height",
                "center on paper-colored 1024×725 canvas",
            ]
    _write_rows(source_path, sources)
    _write_rows(out / "sources_and_licenses.jsonl", sources)
    _write_rows(out / "stage3-exclusions.jsonl", [*exclusions, *rejected])
    _write_rows(
        out / "stage3-siglip-risk.jsonl",
        [
            {
                "sha256": candidate.source["sha256"],
                "title": candidate.source["title"],
                "risk": risk,
            }
            for candidate, risk in candidates
        ],
    )
    _write_json(
        out / "stage3-screening-summary.json",
        {
            "dataset_version": VERSION,
            "counts": dict(counts),
            "subtypes": dict(subtypes),
            "human_accepted": 0,
            "cross_reference_phash_minimum": min(
                _min_distance(a.signatures.values(), b.signatures.values())
                for (a, _), (b, _) in combinations(selected, 2)
            ),
            "siglip_revision": SIGLIP_REVISION,
            "siglip_hashes": _SIGLIP_HASHES,
            "siglip_risk_prompts": _RISK_V2,
            "siglip_category_prompts": _SAFE_V2,
            "siglip_risk_probability_minimum": MIN_RISK_PROBABILITY,
            "siglip_risk_margin_minimum": MIN_RISK_MARGIN,
            "min_rgb_foreground": min(
                candidate.rgb_foreground for candidate, _ in selected
            ),
            "min_lab_foreground": min(
                candidate.lab_foreground for candidate, _ in selected
            ),
        },
    )
    _write_review_index(out, sources, stage12_links)


def _write_review_index(
    out: Path, sources: list[dict], stage12_links: list[str]
) -> None:
    by_name = {row["task_name"]: row for row in sources}
    ledger = _rows(out / "stage3-human-review.jsonl")
    lines = [
        "# RoboPaint v2 人工复核索引",
        "",
        "Stage 3 共 400 张，20 页，每页 20 张，按 SigLIP 风险从高到低排序。请核对桥梁、鸟类、自行车、画作中的车辆、塔尖截断、水印或扫描边框，以及主题辨识度。",
        "",
        "可按 `页码-格号` 或任务名标记需换的图，格号从左到右、从上到下。台账当前 0/400 通过。",
        "",
    ]
    for link in stage12_links:
        lines.append(f"- [Stage 1/2 预览]({link})")
    if stage12_links:
        lines.append("")
    for page, batch in enumerate(_batches(ledger, 20), 1):
        lines += [
            f"## [第 {page:02d} 页]({batch[0]['sheet']})",
            "",
            "| 格号 | 任务 | 图片和来源 | 类别 |",
            "| --- | --- | --- | --- |",
        ]
        for cell in batch:
            row = by_name[cell["task_name"]]
            title = (
                row["title"]
                .replace("|", "\\|")
                .replace("[", "\\[")
                .replace("]", "\\]")
                .replace("\n", " ")
            )
            lines.append(
                f"| {cell['slot']:02d} | [{cell['task_name']}]({cell['reference_image']}) | [{title}](<{row['source_url']}>) | {row['v2_subtype']} |"
            )
        lines.append("")
    (out / "人工复核索引.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--manifest", type=Path, required=True, action="append")
    prepare.add_argument("--prior", type=Path, required=True)
    prepare.add_argument("--sources-root", type=Path)
    prepare.add_argument("--out", type=Path, required=True)
    rank = sub.add_parser("rank")
    rank.add_argument("--prepared", type=Path, required=True)
    rank.add_argument("--out", type=Path, required=True)
    rank.add_argument("--siglip-model", type=Path, required=True)
    rank.add_argument("--device", default="cuda:0")
    rank.add_argument("--batch-size", type=int, default=6)
    review = sub.add_parser("review")
    review.add_argument("--prepared", type=Path, required=True, action="append")
    review.add_argument("--ranking", type=Path, required=True, action="append")
    review.add_argument("--out", type=Path, required=True)
    review.add_argument("--stage12-link", action="append", default=[])
    review.add_argument("--visually-screened", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.action == "prepare":
        _prepare(args.out, args.manifest, args.prior, args.sources_root)
    elif args.action == "rank":
        _rank(args.prepared, args.out, args.siglip_model, args.device, args.batch_size)
    else:
        _review(
            args.prepared,
            args.ranking,
            args.out,
            args.stage12_link,
            args.visually_screened,
        )


if __name__ == "__main__":
    main()
