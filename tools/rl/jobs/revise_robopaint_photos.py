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

"""Apply explicit Stage 3 photo substitutions while preserving the original draft."""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from tools.rl.jobs import curate_robopaint_photos as photos


def _within(root: Path, relative: str) -> Path:
    path = (root / relative).resolve(strict=True)
    path.relative_to(root)
    return path


def _delta_sheets(draft: Path, revision: Path, rows: list[dict[str, Any]]) -> None:
    output = revision / "review-delta-sheets"
    output.mkdir()
    thumb_size = (370, 262)
    margin, cell_height, rows_per_sheet = 12, 292, 4
    font = ImageFont.load_default(size=15)
    for start in range(0, len(rows), rows_per_sheet):
        batch = rows[start : start + rows_per_sheet]
        sheet = Image.new(
            "RGB",
            (2 * thumb_size[0] + 3 * margin, len(batch) * cell_height + margin),
            (247, 247, 248),
        )
        draw = ImageDraw.Draw(sheet)
        name = f"stage3-review-delta-{start // rows_per_sheet + 1:02d}.png"
        for index, row in enumerate(batch):
            y = margin + index * cell_height
            for column, (source, label, color) in enumerate(
                ((draft, "Prior", (130, 28, 29)), (revision, "Proposed", (13, 92, 63)))
            ):
                x = margin + column * (thumb_size[0] + margin)
                with Image.open(_within(source, row["reference_image"])) as decoded:
                    image = ImageOps.contain(
                        decoded, thumb_size, Image.Resampling.LANCZOS
                    )
                sheet.paste(image, (x + (thumb_size[0] - image.width) // 2, y))
                draw.text(
                    (x, y + thumb_size[1] + 3),
                    f"{label} {row['task_name']}",
                    color,
                    font=font,
                )
            row["review_delta_sheet"] = f"review-delta-sheets/{name}"
            row["review_delta_slot"] = index + 1
        photos._png(sheet, output / name)


def _read_plan(
    path: Path,
    previous: dict[str, dict[str, Any]],
    originals: dict[str, dict[str, Any]],
    available_titles: set[str],
    retired_originals: set[str],
) -> list[dict[str, Any]]:
    rows = photos._rows(path)
    names = {row["task_name"] for row in rows}
    replacements = {row["replacement_original_sha256"] for row in rows}
    if not rows or len(rows) != len(names) or len(rows) != len(replacements):
        raise ValueError(
            "The replacement plan needs unique task and replacement identities"
        )
    unavailable = retired_originals | {row["sha256"] for row in previous.values()}
    if replacements & unavailable:
        raise ValueError("The replacement plan reuses a current or retired original")
    for row in rows:
        prior = previous[row["task_name"]]
        replacement = originals[row["replacement_original_sha256"]]
        if row["previous_reference_sha256"] != prior["reference_sha256"]:
            raise ValueError(f"Prior reference SHA-256 differs for {row['task_name']}")
        if (
            replacement["category"] != prior["category"]
            or replacement["title"] not in available_titles
        ):
            raise ValueError(
                f"Replacement for {row['task_name']} must be an unused screened photo of the same category"
            )
        if not isinstance(row["reason"], str) or not row["reason"].strip():
            raise ValueError(f"A review reason is required for {row['task_name']}")
    return rows


def _retirement_history(draft: Path) -> list[dict[str, Any]]:
    ledger = draft / "stage3-retired-originals.jsonl"
    # The first revision format recorded retired originals in its delta.
    if not ledger.is_file():
        ledger = draft / "stage3-review-delta.jsonl"
    return photos._rows(ledger) if ledger.is_file() else []


def _risk_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row[key]
        for key in (
            "variants",
            "excluded",
            "best_margin",
            "risk_probability",
            "category_probability",
        )
    }


def _copy_exact(source: Path, destination: Path, expected_sha256: str) -> None:
    data = source.read_bytes()
    if photos._sha256(data) != expected_sha256:
        raise ValueError(f"Reference SHA-256 differs for {source}")
    destination.write_bytes(data)


def _check_revised_hashes(receipts: list[dict[str, Any]]) -> int:
    if Counter(row["category"] for row in receipts) != photos.QUOTAS:
        raise ValueError("The revision violates the Stage 3 category quotas")
    if len({row["sha256"] for row in receipts}) != len(receipts):
        raise ValueError("The revision contains duplicate original photos")
    if len({row["reference_sha256"] for row in receipts}) != len(receipts):
        raise ValueError("The revision contains duplicate cropped references")
    hashes = [[int(value, 16) for value in row["phash"].values()] for row in receipts]
    minimum = min(
        (left ^ right).bit_count()
        for a, b in itertools.combinations(hashes, 2)
        for left, right in itertools.product(a, b)
    )
    if minimum <= photos.MAX_PHASH_DISTANCE:
        raise ValueError(
            f"The revision contains pHash near duplicates at distance {minimum}"
        )
    return minimum


def _build_revision(
    draft: Path,
    screened_root: Path,
    raw: Path,
    plan_path: Path,
    output: Path,
    review_ledger: Path | None,
) -> None:
    catalog_path = draft / "stage3-catalog.jsonl"
    catalog = photos._rows(catalog_path)
    previous = {
        row["task_name"]: row
        for row in photos._rows(draft / "stage3-sources-and-licenses.jsonl")
    }
    prior_reviews = photos._rows(review_ledger or draft / "stage3-human-review.jsonl")
    old_reviews = {row["task_name"]: row for row in prior_reviews}
    if len(prior_reviews) != len(previous) or old_reviews.keys() != previous.keys():
        raise ValueError("The prior review ledger must name every task exactly once")
    raw_sources = {row["sha256"]: row for row in photos._rows(raw / "originals.jsonl")}
    exclusions_name = "stage3-exclusions.jsonl"
    risk_name = "stage3-siglip-risk.jsonl"
    if (
        not (screened_root / exclusions_name)
        .read_bytes()
        .startswith((draft / exclusions_name).read_bytes())
    ):
        raise ValueError("The screened archive replaced prior exclusion evidence")
    exclusions = photos._rows(screened_root / exclusions_name)
    available_titles = {row["photo"] for row in exclusions if row["stage"] == "quota"}
    risk_rows = photos._rows(screened_root / risk_name)
    risks = {row["original_sha256"]: _risk_row(row) for row in risk_rows}
    if len(risks) != len(risk_rows) or any(
        risks.get(row["original_sha256"]) != _risk_row(row)
        for row in photos._rows(draft / risk_name)
    ):
        raise ValueError("The screened archive changed prior SigLIP evidence")
    history = _retirement_history(draft)
    retired_originals = {row["previous_original_sha256"] for row in history}
    plans = _read_plan(
        plan_path, previous, raw_sources, available_titles, retired_originals
    )
    plan_by_task = {row["task_name"]: row for row in plans}
    if review_ledger is not None:
        expected_statuses = {
            name: "rejected" if name in plan_by_task else "accepted"
            for name in previous
        }
        if {
            name: row["status"] for name, row in old_reviews.items()
        } != expected_statuses:
            raise ValueError(
                "The supplied review decisions do not match the replacement plan"
            )
    replacements = [raw_sources[row["replacement_original_sha256"]] for row in plans]
    rejects: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(
        prefix=".stage3-review-", dir=output.parent
    ) as scratch_dir:
        scratch = Path(scratch_dir)
        candidates = photos._verified_crops(raw, scratch, replacements, rejects)
        if rejects:
            raise ValueError(
                f"A replacement failed source or foreground validation: {rejects}"
            )
        screened = {}
        for candidate in candidates:
            digest = candidate.source["sha256"]
            screened_crop = _within(screened_root, f"eligible-crops/{digest}.png")
            with (
                Image.open(screened_crop) as stored,
                Image.open(candidate.crop) as rebuilt,
            ):
                if (
                    stored.format != "PNG"
                    or stored.mode != "RGB"
                    or stored.size != rebuilt.size
                    or stored.tobytes() != rebuilt.tobytes()
                ):
                    raise ValueError(
                        f"Replacement pixels differ from the model-screened crop {digest}"
                    )
            if risks[digest]["excluded"]:
                raise ValueError(
                    f"Replacement {digest} failed the original SigLIP gate"
                )
            screened[digest] = replace(candidate, crop=screened_crop)

        revision = scratch / "revision"
        (revision / "stage3").mkdir(parents=True)
        revised_catalog, revised_receipts, deltas = [], [], []
        for original_task in catalog:
            task = dict(original_task)
            name = task["task_name"]
            source = previous[name]
            relative = task["reference_image"]
            old_image = _within(draft, relative)
            if (revision / relative).parent != revision / "stage3":
                raise ValueError(f"Unexpected Stage 3 payload path {relative}")
            if (
                source["reference_sha256"] != task["reference_sha256"]
                or old_reviews[name]["reference_sha256"] != task["reference_sha256"]
            ):
                raise ValueError(f"The previous draft references disagree for {name}")
            plan = plan_by_task.get(name)
            if plan is None:
                _copy_exact(old_image, revision / relative, task["reference_sha256"])
                revised_receipts.append(source)
            else:
                if photos._sha256(old_image.read_bytes()) != task["reference_sha256"]:
                    raise ValueError(f"The previous draft PNG differs for {name}")
                digest = plan["replacement_original_sha256"]
                candidate = screened[digest]
                replacement_png = candidate.crop.read_bytes()
                task["reference_sha256"] = photos._sha256(replacement_png)
                (revision / relative).write_bytes(replacement_png)
                revised_receipts.append(
                    photos._source_receipt(candidate, task, risks[digest])
                )
                deltas.append(
                    {
                        **plan,
                        "category": source["category"],
                        "reference_image": relative,
                        "previous_original_sha256": source["sha256"],
                        "previous_source_url": source["source_url"],
                        "replacement_reference_sha256": task["reference_sha256"],
                        "replacement_source_url": candidate.source["source_url"],
                        "replacement_creator": candidate.source["creator"],
                        "replacement_license": candidate.source["license"],
                        "status": "pending",
                    }
                )
            revised_catalog.append(task)

        minimum = _check_revised_hashes(revised_receipts)
        for filename in (
            "stage3-exclusions.jsonl",
            "stage3-siglip-risk.jsonl",
            "stage3-risk-controls.jsonl",
            "stage3-risk-control-summary.json",
            "prefetch-exclusions.jsonl",
            "prefetch-queries.jsonl",
        ):
            archive = (
                screened_root if filename in (exclusions_name, risk_name) else draft
            )
            shutil.copyfile(archive / filename, revision / filename)
        photos._write_rows(revision / catalog_path.name, revised_catalog)
        photos._write_rows(
            revision / "stage3-sources-and-licenses.jsonl", revised_receipts
        )
        photos._contact_sheets(revision, revised_receipts)
        ledger = revision / "stage3-human-review.jsonl"
        review = photos._rows(ledger)
        unchanged_fields = ("status", "reviewer", "reviewed_utc", "notes")
        for row in review:
            if row["task_name"] not in plan_by_task:
                row.update(
                    {
                        field: old_reviews[row["task_name"]][field]
                        for field in unchanged_fields
                    }
                )
        ledger.unlink()
        photos._write_rows(ledger, review)
        _delta_sheets(draft, revision, deltas)
        photos._write_rows(revision / "stage3-review-plan.jsonl", plans)
        photos._write_rows(revision / "stage3-review-delta.jsonl", deltas)
        retirement_fields = (
            "task_name",
            "previous_original_sha256",
            "previous_reference_sha256",
            "previous_source_url",
            "reason",
        )
        photos._write_rows(
            revision / "stage3-retired-originals.jsonl",
            [
                {field: row[field] for field in retirement_fields}
                for row in history + deltas
            ],
        )
        summary = {
            "base_catalog_sha256": photos._sha256(catalog_path.read_bytes()),
            "revised_catalog_sha256": photos._sha256(
                (revision / catalog_path.name).read_bytes()
            ),
            "changed_reference_count": len(deltas),
            "unchanged_reference_count": len(catalog) - len(deltas),
            "replacements_by_category": dict(
                Counter(row["category"] for row in deltas)
            ),
            "minimum_cross_reference_phash_distance": minimum,
            "retired_original_count": len(history) + len(deltas),
        }
        if review_ledger is not None:
            summary["prior_review_ledger_sha256"] = photos._sha256(
                review_ledger.read_bytes()
            )
        photos._write_json(revision / "stage3-review-delta-summary.json", summary)
        screening = json.loads(
            (draft / "stage3-screening-summary.json").read_text(encoding="utf-8")
        )
        screening["visual_revision"] = summary
        screening["review_status"] = "pending"
        screening["reviewed_photos"] = sum(row["status"] != "pending" for row in review)
        screening["prior_siglip_candidate_count"] = len(photos._rows(draft / risk_name))
        screening["siglip_candidate_count"] = len(risks)
        photos._write_json(revision / "stage3-screening-summary.json", screening)
        revision.rename(output)
    print(json.dumps(summary, sort_keys=True), flush=True)


def main() -> None:
    """Build an audited review revision without changing the prior task identities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-root", type=Path, required=True)
    parser.add_argument(
        "--screened-root",
        type=Path,
        help="Original screened archive holding the eligible crops",
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--review-ledger",
        type=Path,
        help="Exact accepted and rejected decisions for the prior draft",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draft, raw = (
        args.draft_root.resolve(strict=True),
        args.raw_root.resolve(strict=True),
    )
    output = args.out.resolve()
    screened_root = (args.screened_root or draft).resolve(strict=True)
    if output.exists() or any(
        output.is_relative_to(root) for root in (draft, screened_root, raw)
    ):
        parser.error(
            "--out must be a new directory outside the prior draft and source archive"
        )
    review_ledger = (
        args.review_ledger.resolve(strict=True) if args.review_ledger else None
    )
    _build_revision(
        draft, screened_root, raw, args.plan.resolve(strict=True), output, review_ledger
    )


if __name__ == "__main__":
    main()
