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

"""Run the one-time RoboPaintBench ranking check after freezing calibration."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.stats import kendalltau, spearmanr

from robots.rl.envs.robopaint import CANVAS_SIZE, PAPER_RGB
from robots.rl.reward.robopaint_scorer import DINO_MODEL, SIGLIP_MODEL, RoboPaintScorer
from tools.rl.jobs.calibrate_robopaint_scorer import (
    canonical_bytes,
    digest,
    model_binding,
    prepare_corpus,
    read_frozen,
)

BENCH_COMMIT = "67e9adbb487f3816f55c7c93502db86de37a138b"
RAW_BASE = (
    f"https://raw.githubusercontent.com/P90-RushB/robopaint-bench/{BENCH_COMMIT}/"
)
BLOB_BASE = f"https://github.com/P90-RushB/robopaint-bench/blob/{BENCH_COMMIT}/"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(source: dict[str, Any], root: Path) -> bytes:
    if not source["source_url"].startswith((RAW_BASE, BLOB_BASE)):
        raise ValueError(f"Expected a source URL pinned to {BENCH_COMMIT}")
    path = (root / source["path"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Official asset {path} escaped the sealed directory")
    data = path.read_bytes()
    found = digest(data)
    if found != source["sha256"]:
        raise ValueError(f"Official asset SHA-256 mismatch: {path}, found {found}")
    return data


def _load_manifest(path: Path) -> tuple[dict, bytes, list[tuple[dict, bytes]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["commit"] != BENCH_COMMIT or data["track"] != "golden_gate":
        raise ValueError("Expected the pinned RoboPaintBench golden_gate manifest")
    entries = data["entries"]
    if (
        len(entries) != 11
        or len({row["model"] for row in entries}) != 11
        or any(type(row["official_rank"]) is not int for row in entries)
        or {row["official_rank"] for row in entries} != set(range(1, 12))
    ):
        raise ValueError("Expected exactly 11 distinct official models with ranks 1–11")
    root = path.parent.resolve()
    ranking = json.loads(_read(data["rank_source"], root))
    collection = json.loads(_read(data["results_source"], root))
    if (
        ranking["status"] != "provided"
        or ranking["case_id"] != "golden_gate"
        or collection["case_id"] != "golden_gate"
    ):
        raise ValueError(
            "Official ranking and collection must both describe Golden Gate"
        )
    published_rank = {}
    rank = 1
    for tier in ranking["tiers"]:
        for model_id in tier["model_ids"]:
            if model_id in published_rank:
                raise ValueError(f"Official ranking repeats model {model_id}")
            published_rank[model_id] = rank
        rank += len(tier["model_ids"])
    if {row["model"]: row["official_rank"] for row in entries} != published_rank:
        raise ValueError(
            "Blind manifest rank assignments differ from the published official tiers"
        )
    published = {model["id"]: model for model in collection["models"]}
    if set(published) != set(published_rank):
        raise ValueError(
            "Official artwork collection differs from the ranked model set"
        )
    target = collection["target"]["reference"]
    if data["reference"]["sha256"] != target["sha256"]:
        raise ValueError("Blind reference differs from published reference")
    reference = _read(data["reference"], root)
    canvases = []
    for row in entries:
        model = published[row["model"]]
        [attempt] = [
            entry["canvas"] for entry in model["attempts"] if entry["attempt"] == 3
        ]
        if row["painting"]["sha256"] != attempt["sha256"] or row["painting"][
            "source_url"
        ] not in {
            RAW_BASE + "site/" + attempt["path"],
            BLOB_BASE + "site/" + attempt["path"],
        }:
            raise ValueError(
                f"Blind canvas differs from published attempt 3 for {row['model']}"
            )
        if Path(row["painting"]["path"]).name != "attempt-03.png":
            raise ValueError(
                "Each official rank must refer to the third official attempt"
            )
        canvas = _read(row["painting"], root)
        with Image.open(io.BytesIO(canvas)) as image:
            if image.format != "PNG" or image.size != CANVAS_SIZE:
                raise ValueError(
                    f"Unexpected physical official canvas for {row['model']}: {image.format} {image.size}"
                )
            image.load()
        canvases.append(({**row, "label": model["label"]}, canvas))
    return data, reference, sorted(canvases, key=lambda item: item[0]["official_rank"])


def _png(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _fit_reference(raw: bytes) -> bytes:
    with Image.open(io.BytesIO(raw)) as original:
        source = original.convert("RGB")
        if source.size == CANVAS_SIZE and original.format == "PNG":
            return raw
    resized = ImageOps.contain(source, CANVAS_SIZE, Image.Resampling.LANCZOS)
    result = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
    result.paste(
        resized,
        tuple(
            (outer - inner) // 2
            for outer, inner in zip(CANVAS_SIZE, resized.size, strict=True)
        ),
    )
    return _png(result)


def _metrics(ranked: list[dict[str, Any]]) -> dict[str, Any]:
    if len(ranked) != 11:
        raise ValueError("Rank correlation requires the 11 official rows")
    ranking = [-int(row["official_rank"]) for row in ranked]
    scores = [float(row["reward"]) for row in ranked]
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in scores):
        raise ValueError("Official results contain an invalid reward")
    if len(set(scores)) == 1:
        return {
            "n": 11,
            "spearman_rho": None,
            "kendall_tau_b": None,
            "reason": "all scores tied",
        }
    return {
        "n": 11,
        "spearman_rho": float(spearmanr(ranking, scores).statistic),
        "kendall_tau_b": float(kendalltau(ranking, scores, variant="b").statistic),
    }


def _append_row(path: Path, value: dict[str, Any]) -> None:
    with path.open("ab") as stream:
        stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_state(path: Path, value: dict[str, Any]) -> None:
    staged = path.with_suffix(".partial")
    staged.write_bytes(canonical_bytes(value) + b"\n")
    staged.replace(path)


def _controls(
    reference: bytes,
    native_paper: Path | None,
    output: Path,
    scorer: RoboPaintScorer,
) -> list[dict[str, Any]]:
    clean = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
    raw_paper = native_paper.read_bytes() if native_paper else _png(clean)
    with Image.open(io.BytesIO(raw_paper)) as image:
        if image.size != CANVAS_SIZE or not np.all(
            np.asarray(image.convert("RGB")) == PAPER_RGB
        ):
            raise ValueError(
                "Native paper control must consist of exact PAPER_RGB pixels"
            )
    random = np.random.default_rng(62021)
    doodle = clean.copy()
    pencil = ImageDraw.Draw(doodle)
    colors = [(161, 68, 112), (88, 116, 152), (167, 158, 70)]
    for index in range(9):
        points = list(
            zip(random.integers(96, 925, 6), random.integers(66, 659, 6), strict=True)
        )
        pencil.line(points, fill=colors[index % len(colors)], width=20, joint="curve")
    controls = [
        ("native-paper" if native_paper else "exact-PAPER_RGB", raw_paper),
        ("pure-RGB-255", _png(Image.new("RGB", CANVAS_SIZE, "white"))),
        ("deterministic-doodle", _png(doodle)),
        ("uniform-red-orange", _png(Image.new("RGB", CANVAS_SIZE, (185, 79, 48)))),
    ]
    results = [
        {
            "control": name,
            "canvas_sha256": digest(canvas),
            "reference_sha256": digest(reference),
            **scorer.score(canvas, reference),
        }
        for name, canvas in controls
    ]
    synthetic = output / "independent-controls"
    cases = prepare_corpus(synthetic)
    selected = {
        "fork:exact",
        "fork:wrong-color",
        "fork:shift-2",
        "tower:background-only",
        "tower:rough-background",
    }
    for case in cases:
        if case.id not in selected:
            continue
        canvas = (synthetic / case.canvas).read_bytes()
        target = (synthetic / case.reference).read_bytes()
        mask = (
            (synthetic / case.subject_mask).read_bytes() if case.subject_mask else None
        )
        results.append(
            {
                "control": case.id,
                "canvas_sha256": case.canvas_sha256,
                "reference_sha256": case.reference_sha256,
                **scorer.score(canvas, target, mask, stage=case.stage),
            }
        )
    return results


def main() -> None:
    """Validate the frozen handoff and score each official painting once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--frozen-sha256", required=True)
    parser.add_argument("--official-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-paper", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dino-model", default=DINO_MODEL)
    parser.add_argument("--siglip-model", default=SIGLIP_MODEL)
    args = parser.parse_args()
    frozen, config = read_frozen(args.frozen)
    if args.frozen_sha256 != frozen["sha256"]:
        parser.error(f"Frozen receipt digest must be {frozen['sha256']}")
    marker = args.frozen.resolve().with_name(f"{config.version}-blind-state.json")
    if marker.exists():
        raise FileExistsError(f"Blind evaluation was already claimed: {marker}")
    if (
        model_binding(args.dino_model, args.siglip_model, args.device)
        != frozen["binding"]["models"]
    ):
        raise ValueError(
            "The model checkpoints or scorer runtime differ from the frozen calibration"
        )
    scorer = RoboPaintScorer(
        args.device,
        dino_model=args.dino_model,
        siglip_model=args.siglip_model,
        local_files_only=True,
        config=config,
    )
    manifest, original_ref, cases = _load_manifest(args.official_manifest)
    reference = _fit_reference(original_ref)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "normalized-reference.png").write_bytes(reference)
    manifest_sha = digest(args.official_manifest.read_bytes())
    state = {
        "status": "started",
        "started_utc": _now(),
        "out": str(args.out.resolve()),
        "frozen_sha256": frozen["sha256"],
        "scorer_version": config.version,
        "official_manifest_sha256": manifest_sha,
    }
    with marker.open("xb") as stream:
        stream.write(canonical_bytes(state) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())

    ranked = []
    try:
        ledger = args.out / "official-scores.jsonl"
        for item, canvas in cases:
            score = scorer.score(canvas, reference)
            row = {
                "model": item["model"],
                "label": item["label"],
                "official_rank": item["official_rank"],
                "canvas_sha256": item["painting"]["sha256"],
                **score,
            }
            ranked.append(row)
            _append_row(ledger, row)
            print(f"Official score persisted {len(ranked)}/11", flush=True)
        controls = _controls(reference, args.native_paper, args.out, scorer)
        result = {
            "commit": BENCH_COMMIT,
            "track": "golden_gate",
            "official_manifest_sha256": manifest_sha,
            "frozen_sha256": frozen["sha256"],
            "scorer_version": config.version,
            "reference": {
                **manifest["reference"],
                "normalized_sha256": digest(reference),
                "preprocessing": frozen["binding"]["official_reference_preprocessing"],
            },
            "rank_source": manifest["rank_source"],
            "results_source": manifest["results_source"],
            "official": ranked,
            "official_metrics": _metrics(ranked),
            "controls": controls,
            "pure_white_blue_delta": 255 - PAPER_RGB[2],
        }
        report = args.out / "blind-report.json"
        _write_state(report, result)
        state.update(
            status="completed",
            ended_utc=_now(),
            report_sha256=digest(report.read_bytes()),
        )
    except BaseException as failure:
        state.update(
            status="failed",
            ended_utc=_now(),
            official_rows=len(ranked),
            error=f"{type(failure).__name__}: {failure}",
        )
        _write_state(marker, state)
        raise
    _write_state(marker, state)


if __name__ == "__main__":
    main()
