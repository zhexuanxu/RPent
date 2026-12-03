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

"""Unit tests for ``tools/rl/jobs/export_robopaint_subset.py``.

The job is a standalone script rather than an importable package module, so it
is loaded by path. The fixture builds a synthetic dataset with the same stratum
shape as the released package (600 tasks, 200 subject masks, 400 Stage 3
references) but tiny file bodies, because the job only reads bytes to hash them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_TREE = Path(__file__).resolve().parents[4]
_JOB = _TREE / "tools" / "rl" / "jobs" / "export_robopaint_subset.py"

_SPEC = importlib.util.spec_from_file_location("export_robopaint_subset", _JOB)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover - checkout damage
    raise RuntimeError(f"cannot load the subset export job from {_JOB}")
export = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(export)


def test_v2_selection_preserves_quotas_and_required_subjects() -> None:
    receipts = {}
    for subset, count in zip(
        ("1A", "1B", "1C", "1D", "1E", "1F"), (65, 55, 70, 70, 75, 65), strict=True
    ):
        for index in range(count):
            row = {"kind": "stage1", "subset": subset}
            if subset == "1F":
                row.update(family="wordmark" if index < 30 else "letter")
                if index < 30:
                    row["text"] = ("无问", "RPent")[index % 2]
            receipts[f"stage1_{subset}_{index}"] = row
    for index in range(210):
        receipts[f"procedural_{index}"] = {
            "kind": "stage2-procedural",
            "family": f"shape{index % 23}",
        }
    for index in range(250):
        receipts[f"twemoji_{index}"] = {
            "kind": "stage2-twemoji",
            "family": export.TWEMOJI_FAMILIES[index % 9],
        }
    for index in range(40):
        receipts[f"wordmark_{index}"] = {
            "kind": "stage2-wordmark",
            "text": ("具身", "RLinf")[index % 2],
        }
    for category, count in (("A", 140), ("B", 140), ("C", 120)):
        for index in range(count):
            row = {"kind": "stage3", "v2_category": category}
            if category == "B":
                row["v2_subtype"] = "skyline" if index >= 105 else "single-landmark"
            elif category == "C":
                row["v2_subtype"] = "nature" if index % 2 else "still-life"
            receipts[f"stage3_{category}_{index}"] = row
    receipts["stage3_A_0"]["eval_anchor"] = "starry-night"
    receipts["stage3_B_0"]["eval_anchor"] = "bird-nest"
    receipts["stage3_B_139"]["eval_anchor"] = "spring-bamboo"
    dataset = SimpleNamespace(
        kinds=dict(Counter(row["kind"] for row in receipts.values())), receipts=receipts
    )

    stages, evaluation = export._v2_selection(dataset, 107)
    assert list(map(len, stages.values())) == [200, 200, 200]
    assert len(set(evaluation)) == 30
    assert set(evaluation) <= {name for names in stages.values() for name in names}
    assert {receipts[name]["subset"] for name in evaluation[:10]} == set(
        STAGE1_SUBSET_SIZES
    )
    assert sum(receipts[name].get("family") == "wordmark" for name in stages[1]) == 15
    assert Counter(receipts[name]["kind"] for name in stages[2]) == {
        "stage2-procedural": 80,
        "stage2-twemoji": 100,
        "stage2-wordmark": 20,
    }
    assert Counter(receipts[name]["v2_category"] for name in stages[3]) == {
        "A": 70,
        "B": 70,
        "C": 60,
    }
    assert (
        sum(receipts[name].get("v2_subtype") == "skyline" for name in stages[3]) <= 17
    )
    assert {"stage3_A_0", "stage3_B_0", "stage3_B_139"} <= set(evaluation)
    assert export._v2_selection(dataset, 107) == (stages, evaluation)


STAGE1_SUBSET_SIZES = {"1A": 33, "1B": 27, "1C": 35, "1D": 35, "1E": 38, "1F": 32}

# The released package holds 23 procedural families with 10-11 tasks each; two
# plain-paper and three two-layer tasks per family keep the fixture small while
# preserving every allocation constraint the job enforces.
STAGE2_PROCEDURAL_FAMILIES = (
    "apple",
    "balloon",
    "butterfly",
    "castle",
    "cat",
    "fish",
    "flower",
    "grapes",
    "house",
    "lighthouse",
    "mountain",
    "mushroom",
    "rocket",
    "sailboat",
    "snowman",
    "sunrise",
    "tent",
    "tree",
    "turtle",
    "umbrella",
    "watermelon",
    "whale",
    "windmill",
)
PROCEDURAL_PAPER_PER_FAMILY = 2
PROCEDURAL_LAYERS_PER_FAMILY = 3

TWEMOJI_FAMILY_SIZES = {
    "tools_and_objects": 68,
    "animals": 62,
    "sky": 30,
    "sports_and_music": 22,
    "produce": 20,
    "food": 19,
    "plants": 14,
    "transport": 9,
    "buildings": 6,
}

STAGE3_SIZES = {"landscape": 100, "architecture": 70, "still_life": 90}
STILL_LIFE_PLAIN_COUNT = 12


def _write_bytes(path: Path, payload: bytes) -> str:
    """Write a file and return the SHA-256 of what was written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _task(
    root: Path,
    task_name: str,
    stage: int,
    kind: str,
    **receipt_fields: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create one task record, its receipt, and the files it references."""
    if stage == 3:
        reference = f"stage3/{task_name}.png"
    else:
        reference = f"stage{stage}/{task_name}/reference.png"
    task: dict[str, Any] = {
        "dataset_version": "robopaint-test-v1",
        "environment": "robopaint",
        "goal": "Reproduce the provided reference image.",
        "max_attempts": 1,
        "max_steps_per_attempt": 32,
        "reference_image": reference,
        "reference_sha256": _write_bytes(
            root / reference, f"{task_name}|reference".encode()
        ),
        "seed": 107,
        "stage": stage,
        "task_name": task_name,
    }
    if stage == 2:
        mask = f"stage2/{task_name}/subject_mask.png"
        task["subject_mask"] = mask
        task["subject_mask_sha256"] = _write_bytes(
            root / mask, f"{task_name}|mask".encode()
        )
    receipt: dict[str, Any] = {
        "kind": kind,
        "stage": stage,
        "task_name": task_name,
        "license": "Apache-2.0",
        "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
        **receipt_fields,
    }
    return task, receipt


def _stage3_phashes(names: list[str], minimum: int = 12) -> dict[str, int]:
    """Return 64-bit signatures whose pairwise Hamming distance is at least ``minimum``."""
    salt = 0
    while True:
        values = {
            name: int.from_bytes(
                hashlib.sha256(f"{salt}:{name}".encode()).digest()[:8], "big"
            )
            for name in names
        }
        ordered = sorted(values)
        best = min(
            (values[left] ^ values[right]).bit_count()
            for index, left in enumerate(ordered)
            for right in ordered[index + 1 :]
        )
        if best >= minimum:
            return values
        salt += 1


def _write_manifests(root: Path, tasks: list[dict], receipts: list[dict]) -> None:
    """Write ``catalog.jsonl`` and ``sources_and_licenses.jsonl``."""
    for name, rows in (
        ("catalog.jsonl", tasks),
        ("sources_and_licenses.jsonl", receipts),
    ):
        root.mkdir(parents=True, exist_ok=True)
        with (root / name).open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _build_dataset(root: Path) -> dict[str, Any]:
    """Build the synthetic released package with the released stratum shape."""
    tasks: list[dict] = []
    receipts: list[dict] = []
    index: dict[str, Any] = {
        "stage1": {},
        "procedural": {},
        "twemoji": {},
        "stage3": {},
    }

    for subset in sorted(STAGE1_SUBSET_SIZES):
        names = []
        for number in range(1, STAGE1_SUBSET_SIZES[subset] + 1):
            name = f"stage1_{subset}_{number:04d}"
            task, receipt = _task(root, name, 1, "stage1", subset=subset)
            tasks.append(task)
            receipts.append(receipt)
            names.append(name)
        index["stage1"][subset] = names

    for family in STAGE2_PROCEDURAL_FAMILIES:
        groups = {"paper": [], "two-layer": []}
        number = 0
        for background, count in (
            ("paper", PROCEDURAL_PAPER_PER_FAMILY),
            ("two-layer", PROCEDURAL_LAYERS_PER_FAMILY),
        ):
            for _ in range(count):
                number += 1
                name = f"stage2_{family}_{number:04d}"
                task, receipt = _task(
                    root,
                    name,
                    2,
                    "stage2-procedural",
                    family=family,
                    background=background,
                )
                tasks.append(task)
                receipts.append(receipt)
                groups[background].append(name)
        index["procedural"][family] = groups

    for family, size in sorted(TWEMOJI_FAMILY_SIZES.items()):
        names = []
        for number in range(1, size + 1):
            name = f"stage2_twemoji_{family}_{number:04d}"
            task, receipt = _task(
                root, name, 2, "stage2-twemoji", family=family, background="paper"
            )
            tasks.append(task)
            receipts.append(receipt)
            names.append(name)
        index["twemoji"][family] = names

    stage3_names: list[str] = []
    plain_assigned = 0
    for category, size in STAGE3_SIZES.items():
        source_category = "still-life" if category == "still_life" else category
        names = []
        for number in range(1, size + 1):
            name = f"stage3_{category}_{number:04d}"
            if category != "still_life":
                ratio = 0.99 + number / (size * 10.0)
            elif plain_assigned < STILL_LIFE_PLAIN_COUNT:
                plain_assigned += 1
                ratio = 0.70 + 0.01 * plain_assigned
            else:
                ratio = 0.99 + (number - STILL_LIFE_PLAIN_COUNT) / (size * 10.0)
            task, receipt = _task(
                root,
                name,
                3,
                "stage3",
                category=source_category,
                rgb_non_blank_ratio=ratio,
                lab_foreground_ratio=0.5,
                phash=dict.fromkeys(export.PHASH_VARIANTS, "0" * 16),
            )
            tasks.append(task)
            receipts.append(receipt)
            names.append(name)
        index["stage3"][category] = names
        stage3_names.extend(names)

    phashes = _stage3_phashes(stage3_names)
    for receipt in receipts:
        if receipt["kind"] == "stage3":
            value = f"{phashes[receipt['task_name']]:016x}"
            receipt["phash"] = dict.fromkeys(export.PHASH_VARIANTS, value)

    _write_manifests(root, tasks, receipts)
    index["root"] = root
    index["tasks"] = tasks
    index["receipts"] = receipts
    return index


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL manifest."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build the synthetic released package once for the whole module."""
    return _build_dataset(tmp_path_factory.mktemp("robopaint-dataset"))


def test_allocations_and_eval_subset(dataset: dict[str, Any], tmp_path: Path) -> None:
    """The export honours every stratum quota and the eval set stays a subset."""
    out = tmp_path / "out"
    summary = export.export_subset(
        dataset["root"], out, seed=107, eval_count_per_stage=10
    )

    assert summary["counts"] == {
        "catalog_600": 600,
        "stage1_200": 200,
        "stage2_200": 200,
        "stage3_200": 200,
        "stage2_procedural": 100,
        "stage2_twemoji": 100,
        "eval_ds_flash_30": 30,
    }
    assert summary["stage1_subsets"] == STAGE1_SUBSET_SIZES
    assert summary["stage2_procedural_background"] == {"paper": 40, "two-layer": 60}
    assert set(summary["stage2_procedural_families"]) == set(STAGE2_PROCEDURAL_FAMILIES)
    assert set(summary["stage2_procedural_families"].values()) == {4, 5}
    assert set(summary["stage2_twemoji_families"]) == set(TWEMOJI_FAMILY_SIZES)
    assert sum(summary["stage2_twemoji_families"].values()) == 100
    assert all(count >= 1 for count in summary["stage2_twemoji_families"].values())
    assert summary["stage3_categories"] == {
        "architecture": 60,
        "landscape": 80,
        "still-life": 60,
    }
    assert summary["stage3_still_life_backdrops"]["plain_backdrop"] >= 1
    assert summary["verification"]["reference_images_verified"] == 600
    assert summary["verification"]["subject_masks_verified"] == 200
    assert summary["verification"]["sha256_mismatches"] == 0
    assert summary["stage3_phash"]["selected_200_min_distance"] >= 12
    assert summary["stage3_phash"]["released_stage3_pool_min_distance"] >= 12

    catalog = _read_jsonl(out / "catalog_600.jsonl")
    names = [row["task_name"] for row in catalog]
    assert len(names) == len(set(names)) == 600
    stages = [row["stage"] for row in catalog]
    assert stages == sorted(stages)

    source = {row["task_name"]: row for row in dataset["tasks"]}
    for row in catalog:
        assert row == source[row["task_name"]]
    assert all("subject_mask" in row for row in catalog if row["stage"] == 2)
    assert all("subject_mask" not in row for row in catalog if row["stage"] != 2)

    blocks = {
        stage: _read_jsonl(out / name)
        for stage, name in (
            (1, "stage1_200.jsonl"),
            (2, "stage2_200.jsonl"),
            (3, "stage3_200.jsonl"),
        )
    }
    assert all(len(rows) == 200 for rows in blocks.values())
    assert all(row["stage"] == stage for stage, rows in blocks.items() for row in rows)
    stage_sets = {
        stage: {row["task_name"] for row in rows} for stage, rows in blocks.items()
    }
    assert stage_sets[1] | stage_sets[2] | stage_sets[3] == set(names)
    assert not stage_sets[1] & stage_sets[2]
    assert not stage_sets[2] & stage_sets[3]
    assert not stage_sets[1] & stage_sets[3]
    assert [row["task_name"] for row in blocks[1]] == names[:200]
    assert [row["task_name"] for row in blocks[2]] == names[200:400]
    assert [row["task_name"] for row in blocks[3]] == names[400:]

    eval_rows = _read_jsonl(out / "eval_ds_flash_30.jsonl")
    eval_names = [row["task_name"] for row in eval_rows]
    assert len(eval_names) == 30
    assert set(eval_names) <= set(names)
    assert all(row == source[row["task_name"]] for row in eval_rows)

    evaluation = summary["eval_ds_flash_30"]
    assert evaluation["task_names"] == eval_names
    assert evaluation["stage1_subsets"] == {
        "1A": 2,
        "1B": 1,
        "1C": 2,
        "1D": 2,
        "1E": 2,
        "1F": 1,
    }
    assert evaluation["stage2_procedural_background"] == {"paper": 2, "two-layer": 3}
    assert sum(evaluation["stage2_twemoji_families"].values()) == 5
    assert len(evaluation["stage2_twemoji_families"]) == 5
    assert evaluation["stage3_categories"] == {
        "architecture": 3,
        "landscape": 4,
        "still-life": 3,
    }
    roles = {
        row["task_name"]: row["still_life_role"]
        for row in evaluation["tasks"]
        if row["still_life_role"] is not None
    }
    assert set(roles.values()) == {"plain_backdrop", "full_scene"}
    assert summary["set_relations"]["eval_is_subset_of_catalog_600"] is True

    for name in (
        "catalog_600.jsonl",
        "stage1_200.jsonl",
        "stage2_200.jsonl",
        "stage3_200.jsonl",
        "eval_ds_flash_30.jsonl",
    ):
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
        assert summary["files"]["sha256"][name] == digest


def test_tampered_reference_and_mask_are_rejected(
    dataset: dict[str, Any], tmp_path: Path
) -> None:
    """A reference or mask whose bytes disagree with the manifest aborts the export."""
    root = dataset["root"]
    export.export_subset(root, tmp_path / "out", seed=107, eval_count_per_stage=10)
    catalog = _read_jsonl(tmp_path / "out" / "catalog_600.jsonl")
    victim = next(row for row in catalog if row["stage"] == 1)
    masked = next(row for row in catalog if row["stage"] == 2)

    reference_path = root / victim["reference_image"]
    mask_path = root / masked["subject_mask"]
    reference_bytes = reference_path.read_bytes()
    mask_bytes = mask_path.read_bytes()
    try:
        reference_path.write_bytes(reference_bytes + b"tampered")
        with pytest.raises(export.SubsetExportError, match="SHA-256 mismatch"):
            export.export_subset(
                root, tmp_path / "tampered-reference", seed=107, eval_count_per_stage=10
            )
        assert not (tmp_path / "tampered-reference" / "catalog_600.jsonl").exists()

        reference_path.write_bytes(reference_bytes)
        mask_path.write_bytes(mask_bytes + b"tampered")
        with pytest.raises(
            export.SubsetExportError, match="subject_mask.*SHA-256 mismatch"
        ):
            export.export_subset(
                root, tmp_path / "tampered-mask", seed=107, eval_count_per_stage=10
            )
    finally:
        reference_path.write_bytes(reference_bytes)
        mask_path.write_bytes(mask_bytes)


def test_same_seed_is_byte_identical(dataset: dict[str, Any], tmp_path: Path) -> None:
    """One seed reproduces every manifest byte for byte; another seed moves the sample."""
    root = dataset["root"]
    first, second = tmp_path / "first", tmp_path / "second"
    export.export_subset(root, first, seed=107, eval_count_per_stage=10)
    export.export_subset(root, second, seed=107, eval_count_per_stage=10)
    names = (
        "catalog_600.jsonl",
        "stage1_200.jsonl",
        "stage2_200.jsonl",
        "stage3_200.jsonl",
        "eval_ds_flash_30.jsonl",
    )
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes()

    left = json.loads((first / "subset_600_summary.json").read_text(encoding="utf-8"))
    right = json.loads((second / "subset_600_summary.json").read_text(encoding="utf-8"))
    for summary in (left, right):
        summary.pop("out_dir")
    assert left == right

    third = tmp_path / "third"
    export.export_subset(root, third, seed=108, eval_count_per_stage=10)
    assert (third / "catalog_600.jsonl").read_bytes() != (
        first / "catalog_600.jsonl"
    ).read_bytes()
    assert len(_read_jsonl(third / "catalog_600.jsonl")) == 600


def test_unsafe_reference_path_is_rejected(tmp_path: Path) -> None:
    """A manifest path that could escape the dataset root is rejected on load."""
    root = tmp_path / "unsafe"
    task, receipt = _task(root, "stage1_0001", 1, "stage1", subset="1A")
    escaping = dict(task)
    escaping["task_name"] = "stage1_0002"
    escaping["reference_image"] = "../stage1_0002/reference.png"
    escaping["reference_sha256"] = _write_bytes(
        root / "stage1_0002/reference.png", b"x"
    )
    escaping_receipt = dict(receipt)
    escaping_receipt["task_name"] = "stage1_0002"
    _write_manifests(root, [task, escaping], [receipt, escaping_receipt])

    with pytest.raises(export.SubsetExportError, match="segments"):
        export.export_subset(root, tmp_path / "out", seed=107, eval_count_per_stage=10)
