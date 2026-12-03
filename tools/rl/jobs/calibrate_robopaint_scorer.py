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

"""Calibrate the RoboPaint scorer using independent, family-split cases."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from robots.rl.envs.robopaint import CANVAS_SIZE, PAPER_RGB
from robots.rl.reward.robopaint_config import model_file_hashes
from robots.rl.reward.robopaint_scorer import (
    DINO_MODEL,
    DINO_REVISION,
    SIGLIP_MODEL,
    SIGLIP_REVISION,
    RoboPaintScorer,
    ScoreMeasurement,
    ScorerConfig,
    score_measurement,
)

CALIBRATION_PROTOCOL = "robopaint-independent-v1"
PREPROCESSING = ("resize", "paper_letterbox", "mean_letterbox")
FROZEN_SCHEMA = 1
INK = (170, 62, 56)
COLOR_SWAP = (50, 117, 176)


@dataclass(frozen=True)
class Case:
    """One independently classified canvas-target pair."""

    id: str
    family: str
    split: str
    stage: int
    variant: str
    canvas: str
    reference: str
    canvas_sha256: str
    reference_sha256: str
    subject_mask: str | None = None
    subject_mask_sha256: str | None = None
    source: str = "synthetic"
    offset_cm: float | None = None
    measured_offset_cm: float | None = None


@dataclass(frozen=True)
class Comparison:
    """A predeclared ordering within one input family."""

    preferred: str
    other: str
    margin: float = 1e-6
    required: bool = False


def digest(data: bytes) -> str:
    """Return the SHA-256 hex digest of the supplied bytes."""
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(value: Any) -> bytes:
    """Encode a value deterministically for versioning and integrity checks."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def _snapshot_hashes(source: str, repository: str, revision: str) -> dict[str, str]:
    if source == repository:
        from huggingface_hub import snapshot_download

        source = snapshot_download(repository, revision=revision, local_files_only=True)
    return model_file_hashes(Path(source))


def model_binding(dino: str, siglip: str, device: str) -> dict[str, Any]:
    """Describe and hash the exact checkpoints and scorer code."""
    return {
        "dino": {
            "repo": DINO_MODEL,
            "revision": DINO_REVISION,
            "files_sha256": _snapshot_hashes(dino, DINO_MODEL, DINO_REVISION),
        },
        "siglip": {
            "repo": SIGLIP_MODEL,
            "revision": SIGLIP_REVISION,
            "files_sha256": _snapshot_hashes(siglip, SIGLIP_MODEL, SIGLIP_REVISION),
        },
        "software": {
            "torch": version("torch"),
            "transformers": version("transformers"),
            "pillow": version("Pillow"),
            "numpy": version("numpy"),
            "dtype": "float16" if device.startswith("cuda") else "float32",
            "scorer_code_sha256": digest(
                Path(inspect.getfile(RoboPaintScorer)).read_bytes()
            ),
        },
    }


def _dump(path: Path, value: Any) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def _paper() -> Image.Image:
    return Image.new("RGB", CANVAS_SIZE, PAPER_RGB)


def _save(path: Path, image: Image.Image) -> str:
    image.save(path, format="PNG")
    return digest(path.read_bytes())


def _shape(
    family: str, color: tuple[int, int, int], *, thin: bool = False
) -> Image.Image:
    image = _paper()
    draw = ImageDraw.Draw(image)
    points = {
        "angle": [(205, 550), (205, 205), (720, 205), (720, 330)],
        "ring": [(290, 310), (420, 450), (645, 540), (820, 375)],
        "fork": [(260, 165), (500, 365), (260, 565), (760, 565)],
        "steps": [
            (195, 540),
            (390, 540),
            (390, 370),
            (625, 370),
            (625, 190),
            (820, 190),
        ],
    }[family]
    draw.line(points, fill=color, width=17 if thin else 74, joint="curve")
    if not thin:
        draw.ellipse((660, 440, 770, 535), fill=color)
        draw.rectangle((285, 115, 334, 170), fill=color)
    return image


def _offset(image: Image.Image, cm: int) -> Image.Image:
    moved = _paper()
    moved.paste(image, (round(image.width * cm / 48.0), 0))
    return moved


def _scatter(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    pixels = np.asarray(_paper()).copy()
    selected = rng.choice(pixels.shape[0] * pixels.shape[1], size=7800, replace=False)
    pixels.reshape(-1, 3)[selected] = INK
    return Image.fromarray(pixels)


def _stage1(
    family: str,
) -> tuple[Image.Image, Image.Image | None, dict[str, Image.Image], list[tuple]]:
    ref = _shape(family, INK)
    corner = _paper()
    ImageDraw.Draw(corner).rectangle((0, 0, 123, 89), fill=INK)
    images = {
        "exact": ref,
        **{f"shift-{cm}": _offset(ref, cm) for cm in (1, 2, 4)},
        "wrong-color": _shape(family, COLOR_SWAP),
        "mirror": ImageOps.mirror(ref),
        "solid": Image.new("RGB", CANVAS_SIZE, INK),
        "corner": corner,
        "scatter": _scatter(int.from_bytes(family.encode(), "little") % 65536),
        "thin": _shape(family, INK, thin=True),
        "native-paper": _paper(),
        "rgb-white": Image.new("RGB", CANVAS_SIZE, "white"),
    }
    ordering = [
        ("exact", "shift-1"),
        ("shift-1", "shift-2"),
        ("shift-2", "shift-4"),
        ("exact", "wrong-color"),
        ("exact", "mirror"),
        ("shift-2", "solid"),
        ("shift-2", "corner"),
        ("thin", "corner"),
        ("thin", "scatter"),
        ("scatter", "native-paper", 1e-6, False),
    ]
    return ref, None, images, ordering


def _landscape(family: str, *, rough: bool = False) -> Image.Image:
    palette = {
        "house": ((139, 191, 229), (102, 163, 129)),
        "boat": ((168, 206, 241), (80, 151, 188)),
        "tower": ((127, 179, 210), (135, 164, 105)),
        "kite": ((162, 201, 230), (114, 162, 101)),
        "distance": ((168, 197, 225), (84, 133, 149)),
        "city": ((216, 197, 155), (127, 106, 121)),
    }[family]
    if rough:
        base = _paper()
        ImageDraw.Draw(base).rectangle((0, 410, 1023, 724), fill=palette[1])
        return base
    base = Image.new("RGB", CANVAS_SIZE, palette[0])
    ImageDraw.Draw(base).rectangle((0, 441, 1023, 724), fill=palette[1])
    return base


def _subject(family: str, image: Image.Image, fill: int | tuple[int, int, int]) -> None:
    draw = ImageDraw.Draw(image)
    if family == "house":
        draw.polygon(
            [
                (300, 360),
                (510, 195),
                (705, 360),
                (675, 360),
                (675, 590),
                (340, 590),
                (340, 360),
            ],
            fill=fill,
        )
    elif family == "boat":
        draw.polygon([(340, 470), (770, 470), (675, 557), (407, 557)], fill=fill)
        draw.polygon([(525, 435), (525, 175), (735, 435)], fill=fill)
    elif family == "tower":
        draw.rectangle((417, 252, 651, 615), fill=fill)
        draw.polygon([(390, 280), (530, 128), (681, 280)], fill=fill)
    else:
        draw.polygon([(535, 140), (750, 318), (554, 536), (350, 317)], fill=fill)
        draw.line([(545, 491), (468, 564), (616, 580), (510, 656)], fill=fill, width=22)


def _stage2(
    family: str,
) -> tuple[Image.Image, Image.Image | None, dict[str, Image.Image], list[tuple]]:
    background = _landscape(family)
    ref = background.copy()
    _subject(family, ref, INK)
    mask = Image.new("L", CANVAS_SIZE)
    _subject(family, mask, 255)
    rough = _landscape(family, rough=True)
    _subject(family, rough, INK)
    wrong = background.copy()
    _subject(family, wrong, COLOR_SWAP)
    images = {
        "exact": ref,
        "background-only": background,
        "rough-background": rough,
        "wrong-color": wrong,
        "solid": Image.new("RGB", CANVAS_SIZE, INK),
        "native-paper": _paper(),
    }
    ordering = [
        ("exact", "rough-background"),
        ("exact", "wrong-color"),
        ("rough-background", "background-only", 0.10, True),
        ("rough-background", "solid"),
    ]
    return ref, mask, images, ordering


def _stage3(
    family: str,
) -> tuple[Image.Image, Image.Image | None, dict[str, Image.Image], list[tuple]]:
    ref = _landscape(family)
    ink = (88, 99, 127) if family == "distance" else (91, 80, 95)
    draw = ImageDraw.Draw(ref)
    draw.polygon([(0, 510), (400, 158), (552, 273), (640, 218), (926, 516)], fill=ink)
    draw.polygon(
        [(0, 559), (340, 462), (571, 532), (815, 410), (1010, 544)],
        fill=(131, 161, 123),
    )
    draw.ellipse((750, 74, 863, 181), fill=(223, 174, 107))
    translated = _offset(ref, 2)
    mirror = ImageOps.mirror(ref)
    images = {
        "exact": ref,
        "shift-2": translated,
        "mirror": mirror,
        "solid": Image.new("RGB", CANVAS_SIZE, ink),
        "native-paper": _paper(),
    }
    return (
        ref,
        None,
        images,
        [("exact", "shift-2"), ("shift-2", "mirror"), ("shift-2", "solid")],
    )


def prepare_corpus(root: Path) -> list[Case]:
    """Create all predeclared synthetic cases, split by visual family."""
    root.mkdir(parents=True, exist_ok=False)
    specifications = [
        (1, _stage1, ["angle", "ring"], ["fork", "steps"]),
        (2, _stage2, ["house", "boat"], ["tower", "kite"]),
        (3, _stage3, ["distance"], ["city"]),
    ]
    cases = []
    comparisons = []
    for stage, factory, train, holdout in specifications:
        for split, families in (("calibration", train), ("holdout", holdout)):
            for family in families:
                ref, subject, variants, ordering = factory(family)
                folder = root / family
                folder.mkdir()
                target = folder / "reference.png"
                target_sha = _save(target, ref)
                mask = folder / "subject_mask.png" if subject is not None else None
                mask_sha = _save(mask, subject) if mask is not None else None
                for variant, image in variants.items():
                    canvas = folder / f"{variant}.png"
                    cases.append(
                        Case(
                            f"{family}:{variant}",
                            family,
                            split,
                            stage,
                            variant,
                            canvas.relative_to(root).as_posix(),
                            target.relative_to(root).as_posix(),
                            _save(canvas, image),
                            target_sha,
                            mask.relative_to(root).as_posix()
                            if mask is not None
                            else None,
                            mask_sha,
                        )
                    )
                comparisons.extend(
                    Comparison(f"{family}:{high}", f"{family}:{low}", *arguments)
                    for high, low, *arguments in ordering
                )
    _dump(root / "comparisons.json", [asdict(row) for row in comparisons])
    with (root / "cases.jsonl").open("x", encoding="utf-8") as stream:
        for item in cases:
            stream.write(canonical_bytes(asdict(item)).decode() + "\n")
    return cases


def _read_bytes(path: Path, expected: str | None) -> tuple[bytes, str]:
    data = path.read_bytes()
    found = digest(data)
    if expected is not None and expected != found:
        raise ValueError(f"Expected SHA-256 {expected} for {path}, found {found}")
    return data, found


def _read_inputs(case: Case, root: Path) -> tuple[bytes, bytes, bytes | None]:
    canvas, _ = _read_bytes(root / case.canvas, case.canvas_sha256)
    reference, _ = _read_bytes(root / case.reference, case.reference_sha256)
    mask = None
    if case.subject_mask is not None:
        mask, _ = _read_bytes(root / case.subject_mask, case.subject_mask_sha256)
    return canvas, reference, mask


def _load_hardware(path: Path) -> tuple[list[Case], list[Comparison]]:
    out = []
    families = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        family = f"unity:{row['family']}"
        offset = row["offset_cm"]
        achieved = row.get("measured_offset_cm", row.get("achieved_offset_cm"))
        if (
            type(offset) not in {int, float}
            or offset not in {0, 1, 2, 4}
            or type(achieved) not in {int, float}
            or not math.isfinite(achieved)
            or offset in families[family]
        ):
            raise ValueError(f"Invalid independent Unity offset row {row['id']}")
        canvas = (path.parent / row["canvas"]).resolve(strict=True)
        target = (path.parent / row["reference"]).resolve(strict=True)
        _, canvas_sha = _read_bytes(canvas, row.get("canvas_sha256"))
        _, target_sha = _read_bytes(target, row.get("reference_sha256"))
        case = Case(
            f"unity:{row['id']}",
            family,
            "calibration",
            1,
            f"unity-shift-{offset:g}",
            str(canvas),
            str(target),
            canvas_sha,
            target_sha,
            source="unity",
            offset_cm=offset,
            measured_offset_cm=achieved,
        )
        out.append(case)
        families[family][offset] = case
    comparisons = []
    for family, entries in sorted(families.items()):
        if set(entries) != {0, 1, 2, 4}:
            raise ValueError(f"Unity calibration family {family} is missing an offset")
        ordered = [entries[index] for index in (0, 1, 2, 4)]
        measured = [row.measured_offset_cm for row in ordered]
        if (
            measured != sorted(set(measured))
            or len({row.reference_sha256 for row in ordered}) != 1
        ):
            raise ValueError(
                f"Unity calibration offsets in {family} must be distinct and measured against one target"
            )
        if len({row.canvas_sha256 for row in ordered}) != 4:
            raise ValueError(f"Unity calibration family {family} has duplicate exports")
        comparisons.extend(
            Comparison(a.id, b.id, required=True)
            for a, b in itertools.pairwise(ordered)
        )
    if not comparisons:
        raise ValueError("Expected independently measured 0/1/2/4 cm Unity cases")
    return out, comparisons


def _validate_families(
    cases: list[Case], comparisons: list[Comparison]
) -> dict[str, str]:
    groups = defaultdict(set)
    ids = {}
    for case in cases:
        if case.id in ids or case.split not in {"calibration", "holdout"}:
            raise ValueError(f"Invalid calibration ID or split in {case.id}")
        ids[case.id] = case.family
        groups[case.family].add(case.split)
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("One family crossed the calibration–holdout boundary")
    for item in comparisons:
        if ids[item.preferred] != ids[item.other]:
            raise ValueError(f"Comparison crossed case families: {item}")
    return {case.id: case.split for case in cases}


def _candidate_grid() -> list[ScorerConfig]:
    return [
        ScorerConfig(
            tau_lab=lab,
            tau_color=color,
            subject_gate_floor=floor,
            siglip_bias=bias,
            siglip_preprocessing=geometry,
        )
        for lab, color, floor, bias, geometry in itertools.product(
            (14.0, 20.0, 30.0),
            (10.0, 14.0, 22.0),
            (0.0, 0.25),
            (0.0, 0.18),
            PREPROCESSING,
        )
    ]


def _get_measurements(
    cases: list[Case], root: Path, scorer: RoboPaintScorer
) -> dict[str, dict[str, ScoreMeasurement]]:
    by_mode = {}
    for preprocessing in PREPROCESSING:
        scorer.config = replace(scorer.config, siglip_preprocessing=preprocessing)
        by_mode[preprocessing] = {}
        for case in cases:
            canvas, reference, mask = _read_inputs(case, root)
            by_mode[preprocessing][case.id] = scorer.measure(
                canvas, reference, mask, stage=case.stage
            )
        print(f"Measured {len(cases)} pairs with SigLIP {preprocessing}", flush=True)
    return by_mode


def _metrics(
    scores: dict[str, float],
    comparisons: list[Comparison],
    splits: dict[str, str],
    split: str,
) -> dict[str, float | int]:
    checked = [
        (scores[pair.preferred] - scores[pair.other], pair.margin, pair.required)
        for pair in comparisons
        if splits[pair.preferred] == split
    ]
    if not checked:
        raise ValueError(f"No comparisons for {split}")
    margins = [delta for delta, _, _ in checked]
    hard = [(delta, needed) for delta, needed, required in checked if required]
    return {
        "count": len(checked),
        "pass_rate": float(
            np.mean([delta >= minimum for delta, minimum, _ in checked])
        ),
        "hard_passed": sum(delta >= needed for delta, needed in hard),
        "hard_total": len(hard),
        "mean_margin": float(np.mean(margins)),
        "median_margin": float(np.median(margins)),
        "min_required_margin": min((delta for delta, _ in hard), default=0.0),
    }


def _read_manifest(root: Path) -> tuple[list[Case], list[Comparison]]:
    cases = [
        Case(**json.loads(line))
        for line in (root / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    pairs = [
        Comparison(**row)
        for row in json.loads((root / "comparisons.json").read_text(encoding="utf-8"))
    ]
    return cases, pairs


def _config_fields(config: ScorerConfig) -> dict[str, Any]:
    fields = asdict(config)
    del fields["version"]
    return fields


def _write_scores(
    destination: Path,
    cases: list[Case],
    measurements: dict[str, ScoreMeasurement],
    chosen: ScorerConfig,
) -> list[dict[str, Any]]:
    rows = [
        {**asdict(case), **score_measurement(measurements[case.id], chosen)}
        for case in cases
    ]
    with destination.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical_bytes(row).decode() + "\n")
    return rows


def _buckets(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    buckets = defaultdict(list)
    for row in rows:
        marked = row["reward_components"]["non_blank_ratio"]
        level = (
            "<1%"
            if marked < 0.01
            else "1–3%"
            if marked < 0.03
            else "3–20%"
            if marked < 0.20
            else ">=20%"
        )
        buckets[f"{row['split']}/stage{row['stage']}/{level}"].append(row["reward"])
    return {
        key: {
            "count": len(values),
            "min": min(values),
            "median": float(np.median(values)),
            "max": max(values),
            "zeros": sum(value == 0.0 for value in values),
        }
        for key, values in sorted(buckets.items())
    }


def _binding(
    candidate, corpus, comparisons, candidate_sha, hardware_sha, models
) -> dict[str, Any]:
    return {
        "schema": FROZEN_SCHEMA,
        "protocol": CALIBRATION_PROTOCOL,
        "candidate": candidate,
        "inputs_sha256": digest(canonical_bytes([asdict(row) for row in corpus])),
        "comparisons_sha256": digest(
            canonical_bytes([asdict(row) for row in comparisons])
        ),
        "candidates_sha256": candidate_sha,
        "hardware_manifest_sha256": hardware_sha,
        "models": models,
        "official_reference_preprocessing": "aspect-preserving LANCZOS centered on PAPER_RGB",
    }


def read_frozen(path: Path) -> tuple[dict[str, Any], ScorerConfig]:
    """Validate a frozen configuration and return the exact bound scorer options."""
    receipt = json.loads(path.read_text(encoding="utf-8"))
    payload = receipt["binding"]
    fingerprint = digest(canonical_bytes(payload))
    expected_version = "robopaint-v3-" + fingerprint[:12]
    if receipt["sha256"] != fingerprint or receipt["version"] != expected_version:
        raise ValueError("Frozen scorer binding or version digest mismatch")
    if (
        payload["schema"] != FROZEN_SCHEMA
        or payload["protocol"] != CALIBRATION_PROTOCOL
    ):
        raise ValueError("Unsupported scorer calibration protocol")
    if not payload["hardware_manifest_sha256"]:
        raise ValueError(
            "Frozen selection lacks independent Unity calibration evidence"
        )
    expected = {
        "dino": {"repo": DINO_MODEL, "revision": DINO_REVISION},
        "siglip": {"repo": SIGLIP_MODEL, "revision": SIGLIP_REVISION},
    }
    for model, expected_repo in expected.items():
        actual = payload["models"][model]
        if {
            key: actual[key] for key in ("repo", "revision")
        } != expected_repo or not actual.get("files_sha256"):
            raise ValueError("Frozen model revisions differ from scorer models")
    return receipt, ScorerConfig(version=expected_version, **payload["candidate"])


def _run(args, corpus, comparisons, root):
    splits = _validate_families(corpus, comparisons)
    models = model_binding(args.dino_model, args.siglip_model, args.device)
    scorer = RoboPaintScorer(
        args.device,
        dino_model=args.dino_model,
        siglip_model=args.siglip_model,
        local_files_only=True,
    )
    evidence = _get_measurements(corpus, root, scorer)
    evaluated = []
    for candidate in _candidate_grid():
        scores = {
            case.id: score_measurement(
                evidence[candidate.siglip_preprocessing][case.id], candidate
            )["reward"]
            for case in corpus
        }
        evaluated.append(
            {
                "candidate": _config_fields(candidate),
                "calibration": _metrics(scores, comparisons, splits, "calibration"),
                "holdout": _metrics(scores, comparisons, splits, "holdout"),
            }
        )

    def priority(row):
        item = row["calibration"]
        return item["hard_passed"], item["pass_rate"], item["mean_margin"]

    selected = max(evaluated, key=priority)
    chosen = ScorerConfig(**selected["candidate"])
    table = args.out / "candidate-table.json"
    _dump(table, evaluated)
    candidate_sha = digest(table.read_bytes())
    hardware_sha = (
        digest(args.hardware_manifest.read_bytes()) if args.hardware_manifest else None
    )
    binding = _binding(
        _config_fields(chosen), corpus, comparisons, candidate_sha, hardware_sha, models
    )
    fingerprint = digest(canonical_bytes(binding))
    tentative = "robopaint-v3-" + fingerprint[:12]
    hard = selected["holdout"]
    calibrated = selected["calibration"]
    passed = (
        calibrated["hard_passed"] == calibrated["hard_total"]
        and hard["hard_passed"] == hard["hard_total"]
        and hard["pass_rate"] >= 0.80
    )
    if args.freeze and passed:
        chosen = replace(chosen, version=tentative)
    rows = _write_scores(
        args.out / "selected-scores.jsonl",
        corpus,
        evidence[chosen.siglip_preprocessing],
        chosen,
    )
    _dump(
        args.out / "calibration-report.json",
        {
            "protocol": CALIBRATION_PROTOCOL,
            "fit_selection": "calibration only, lexicographic hard comparisons, pass rate and mean margin",
            "minimum_holdout_pass_rate": 0.80,
            "official_used": False,
            "cases": len(corpus),
            "candidates": len(evaluated),
            "metadata": binding,
            "selected": selected,
            "family_holdout_passed": passed,
            "buckets": _buckets(rows),
            "hardware_cases": [asdict(row) for row in corpus if row.source == "unity"],
        },
    )
    if args.freeze:
        if not passed:
            raise ValueError(
                "Selected calibration-only scorer did not pass the predeclared holdout criteria"
            )
        with (args.out / "frozen-config.json").open("x", encoding="utf-8") as file:
            json.dump(
                {"version": tentative, "sha256": fingerprint, "binding": binding},
                file,
                indent=2,
            )
            file.write("\n")
        print(f"Frozen {tentative} sha256={fingerprint}", flush=True)


def main() -> None:
    """Parse the independent calibration invocation and write its evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--case-manifest",
        type=Path,
        help="Existing synthetic corpus directory from --prepare-only",
    )
    parser.add_argument("--hardware-manifest", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dino-model", default=DINO_MODEL)
    parser.add_argument("--siglip-model", default=SIGLIP_MODEL)
    args = parser.parse_args()
    if args.freeze and (args.prepare_only or args.hardware_manifest is None):
        parser.error(
            "--freeze requires a real --hardware-manifest and model evaluation"
        )
    if args.prepare_only and args.case_manifest:
        parser.error("--prepare-only generates a new corpus directory")
    args.out.mkdir(parents=True, exist_ok=False)
    root = args.case_manifest or (args.out / "corpus")
    if args.case_manifest is None:
        prepare_corpus(root)
    if args.prepare_only:
        print(root, flush=True)
        return
    corpus, comparisons = _read_manifest(root)
    if args.hardware_manifest:
        hardware, real_ordering = _load_hardware(args.hardware_manifest)
        corpus.extend(hardware)
        comparisons.extend(real_ordering)
    _run(args, corpus, comparisons, root)


if __name__ == "__main__":
    main()
