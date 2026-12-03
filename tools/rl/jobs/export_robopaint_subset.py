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

"""Export the deterministic RoboPaint 600-task subset and the 30-task eval set.

The job reads a released RoboPaint dataset -- ``catalog.jsonl`` plus
``sources_and_licenses.jsonl`` and the referenced images -- and writes manifests
only. No image is copied, moved, or rewritten. Every selected reference image
and every Stage 2 subject mask is checked against its recorded SHA-256 before
the first output file is created, so a manifest never points at bytes the
dataset does not actually contain.

Each exported catalog manifest (``catalog_600.jsonl``, ``stage1_200.jsonl``,
``stage2_200.jsonl``, ``stage3_200.jsonl``, and ``eval_ds_flash_30.jsonl``)
retains the catalog's original task object, which is consumed directly by
``python -m robots.rl.rollout --tasks-jsonl`` and converted into RLinf's wrapped
training rows (``rlinf/train_*.jsonl``) by RLinf's
``examples/agent/rpent/prepare_tasks.py --robopaint-catalog``. Keys are
serialized with ``sort_keys=True``; nothing is added or dropped.

Selection is deterministic: candidates inside a stratum are sorted by
``task_name`` and sampled with ``random.Random(f"{seed}:{bucket}")``, so one seed
always yields the same subset. Stratum quotas that cannot be satisfied from the
released dataset raise instead of silently shrinking the subset.

The module imports only the standard library, so it runs with the render node's
system ``python3`` where PIL and numpy are absent. It prefers RPent's
``get_logger()`` and falls back to ``logging.getLogger(__name__)`` when ``rpent``
is not importable, which keeps the job usable from a bare dataset directory.

Typical use::

    python3 export_robopaint_subset.py \
        --dataset-root /path/to/robopaint-20261202-v2 \
        --out-dir /path/to/manifests/robopaint-600 \
        --seed 107
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


def _logger(name: str) -> logging.Logger:
    """Return the RPent logger when importable, else the standard library one.

    Args:
      name: Logger name, normally ``__name__``.

    Returns:
      A logger that does not pull the RPent package into the import graph.
    """
    try:
        from rpent.utils.logging import get_logger
    except ImportError:
        return logging.getLogger(name)
    return get_logger(name)


LOGGER = _logger(__name__)

DATASET_VERSION_KEY = "dataset_version"
V2_VERSION = "robopaint-20261202-v2"
CATALOG_NAME = "catalog.jsonl"
SOURCES_NAME = "sources_and_licenses.jsonl"

# Stage 1 is stratified by the ``subset`` receipt field of the released dataset.
STAGE1_SUBSET_ALLOCATION = {"1A": 33, "1B": 27, "1C": 35, "1D": 35, "1E": 38, "1F": 32}

# Stage 2 procedural: 100 tasks over 23 theme families, background split in
# proportion to what the release actually holds (100 ``paper`` : 150
# ``two-layer`` -> 40 : 60).
STAGE2_PROCEDURAL_COUNT = 100
STAGE2_PROCEDURAL_BACKGROUND = {"paper": 40, "two-layer": 60}

# Stage 2 Twemoji: 100 tasks over the 9 whitelisted families.
STAGE2_TWEMOJI_COUNT = 100
TWEMOJI_FAMILIES = (
    "tools_and_objects",
    "animals",
    "sky",
    "sports_and_music",
    "produce",
    "food",
    "plants",
    "transport",
    "buildings",
)

# Stage 3: 200 tasks; still life is sub-stratified by backdrop character.
STAGE3_ALLOCATION = {"landscape": 80, "architecture": 60, "still_life": 60}
STAGE3_SOURCE_CATEGORY = {
    "landscape": "landscape",
    "architecture": "architecture",
    "still_life": "still-life",
}
STAGE3_TASK_PREFIX = {
    "landscape": "stage3_landscape_",
    "architecture": "stage3_architecture_",
    "still_life": "stage3_still_life_",
}

# ``rgb_non_blank_ratio`` is the fraction of canvas pixels that are not
# near-paper-white after the Stage 3 crop and resize. A subject shot on a plain
# or studio backdrop keeps a wide blank area and lands below the threshold; a
# scene shot fills the canvas and lands at or above it.
STILL_LIFE_PLAIN_BACKDROP_MAX_NON_BLANK = 0.99

STAGE_DIRECTORY = {1: "stage1", 2: "stage2", 3: "stage3"}

PHASH_VARIANTS = ("original", "original_mirrored", "crop", "crop_mirrored")
PHASH_BITS = 64
MIN_CROSS_REFERENCE_PHASH_DISTANCE = 12

CATALOG_600_NAME = "catalog_600.jsonl"
STAGE_FILE_NAMES = {
    1: "stage1_200.jsonl",
    2: "stage2_200.jsonl",
    3: "stage3_200.jsonl",
}
EVAL_NAME = "eval_ds_flash_30.jsonl"
SUMMARY_NAME = "subset_600_summary.json"
DATA_FILE_NAMES = (
    CATALOG_600_NAME,
    STAGE_FILE_NAMES[1],
    STAGE_FILE_NAMES[2],
    STAGE_FILE_NAMES[3],
    EVAL_NAME,
)


class SubsetExportError(RuntimeError):
    """Raised when the released dataset cannot support the requested subset."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of objects.

    Args:
      path: File to read.

    Returns:
      One decoded object per non-empty line, in file order.

    Raises:
      SubsetExportError: A line is not a JSON object.
    """
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SubsetExportError(
                    f"{path}:{number} is not valid JSON: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise SubsetExportError(f"{path}:{number} is not a JSON object")
            rows.append(row)
    return rows


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file, streamed so large images stay out of memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _require_relative_posix(value: Any, field: str) -> str:
    """Return a manifest path after proving it is a safe relative POSIX path.

    Args:
      value: Raw field value from the manifest.
      field: Field name, used in the error message.

    Returns:
      The unchanged path when it is relative, POSIX, and free of ``.``/``..``.

    Raises:
      SubsetExportError: The path is empty, absolute, or contains a character or
        segment that could escape the dataset root.
    """
    if not isinstance(value, str) or not value:
        raise SubsetExportError(f"{field} must be a nonempty string, found {value!r}")
    if "\\" in value or ":" in value or "\0" in value:
        raise SubsetExportError(
            f"{field} must be a relative POSIX path, found {value!r}"
        )
    if value.startswith("/"):
        raise SubsetExportError(
            f"{field} must be relative to the dataset root, found {value!r}"
        )
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise SubsetExportError(
            f"{field} must not hold empty, '.' or '..' segments, found {value!r}"
        )
    return value


def _resolve_dataset_file(dataset_root: Path, relative: str, field: str) -> Path:
    """Resolve a manifest path under the dataset root and require it to exist.

    Args:
      dataset_root: Released dataset directory.
      relative: Manifest path already accepted by :func:`_require_relative_posix`.
      field: Field name, used in error messages.

    Returns:
      The existing file path.

    Raises:
      SubsetExportError: The file is missing or resolves outside the dataset root.
    """
    path = dataset_root / relative
    if not path.is_file():
        raise SubsetExportError(
            f"{field} {relative!r} does not exist under {dataset_root}"
        )
    resolved_root = dataset_root.resolve()
    resolved = path.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise SubsetExportError(
            f"{field} {relative!r} resolves outside {resolved_root}: {resolved}"
        )
    return resolved


def _verify_image(
    dataset_root: Path,
    relative: Any,
    digest: Any,
    field: str,
    digest_field: str,
    ledger_key: str,
    ledger: dict[str, Any],
) -> None:
    """Check one manifest image against its recorded SHA-256.

    Args:
      dataset_root: Released dataset directory.
      relative: Manifest path value.
      digest: Manifest SHA-256 value.
      field: Path field name, used in error messages.
      digest_field: Digest field name, used in error messages.
      ledger_key: Counter bucket, either ``reference_image`` or ``subject_mask``.
      ledger: Mutable counters updated in place.

    Raises:
      SubsetExportError: The path is unsafe, missing, or the bytes disagree.
    """
    safe = _require_relative_posix(relative, field)
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in digest)
    ):
        raise SubsetExportError(
            f"{digest_field} must be a 64-character hex SHA-256, found {digest!r}"
        )
    path = _resolve_dataset_file(dataset_root, safe, field)
    actual = _sha256_file(path)
    if actual != digest.lower():
        ledger["mismatches"] += 1
        raise SubsetExportError(
            f"{field} {safe!r} SHA-256 mismatch: manifest={digest.lower()} actual={actual}"
        )
    ledger["bytes_hashed"] += path.stat().st_size
    ledger["files_verified"] += 1
    ledger["by_field"][ledger_key] = ledger["by_field"].get(ledger_key, 0) + 1


def _seeded_order(keys: Iterable[str], seed: int, label: str) -> list[str]:
    """Return stratum keys in a stable, seed-dependent order for tie breaking."""
    ordered = sorted(keys)
    random.Random(f"{seed}:tie:{label}").shuffle(ordered)
    return ordered


def _allocate(
    weights: Mapping[str, int],
    total: int,
    *,
    minimum: int,
    tie_order: Sequence[str],
    label: str,
) -> dict[str, int]:
    """Split ``total`` items across strata with the largest-remainder method.

    Args:
      weights: Available item count per stratum.
      total: Items to allocate.
      minimum: Lower bound per stratum; the stratum must hold at least this many.
      tie_order: Stratum order used when fractional remainders tie.
      label: Name used in error messages.

    Returns:
      Allocation per stratum summing to exactly ``total``.

    Raises:
      SubsetExportError: A stratum holds fewer items than ``minimum``, or the
        available items cannot cover ``total``.
    """
    keys = sorted(weights)
    if not keys:
        raise SubsetExportError(f"{label}: no strata available")
    for key in keys:
        if weights[key] < minimum:
            raise SubsetExportError(
                f"{label}: stratum {key!r} holds {weights[key]} items, fewer than the required {minimum}"
            )
    available = sum(weights.values())
    if available < total:
        raise SubsetExportError(
            f"{label}: {available} candidates cannot cover {total} items"
        )

    divisor = float(available)
    ideal = {key: total * weights[key] / divisor for key in keys}
    allocation = {key: min(weights[key], max(minimum, int(ideal[key]))) for key in keys}
    rank = {key: index for index, key in enumerate(tie_order)}

    def _order(descending: bool) -> list[str]:
        return sorted(
            keys,
            key=lambda key: (
                -(ideal[key] - int(ideal[key]))
                if descending
                else (ideal[key] - int(ideal[key])),
                rank.get(key, len(rank)),
            ),
        )

    shortfall = total - sum(allocation.values())
    while shortfall > 0:
        moved = False
        for key in _order(descending=True):
            if shortfall == 0:
                break
            if allocation[key] < weights[key]:
                allocation[key] += 1
                shortfall -= 1
                moved = True
        if not moved:
            raise SubsetExportError(
                f"{label}: cannot reach {total} items within availability"
            )
    while shortfall < 0:
        moved = False
        for key in _order(descending=False):
            if shortfall == 0:
                break
            if allocation[key] > minimum:
                allocation[key] -= 1
                shortfall += 1
                moved = True
        if not moved:
            raise SubsetExportError(
                f"{label}: cannot reduce to {total} items above the minimum"
            )

    if sum(allocation.values()) != total:
        raise SubsetExportError(
            f"{label}: allocation sums to {sum(allocation.values())}, expected {total}"
        )
    return allocation


def _sample(names: Sequence[str], count: int, seed: int, bucket: str) -> list[str]:
    """Sample ``count`` task names from a stratum, deterministically.

    Args:
      names: Candidate task names for this stratum.
      count: Number to draw.
      seed: Export seed.
      bucket: Stratum identifier folded into the RNG seed.

    Returns:
      The drawn names in ascending order.

    Raises:
      SubsetExportError: The stratum is smaller than the requested count.
    """
    ordered = sorted(names)
    if count > len(ordered):
        raise SubsetExportError(
            f"stratum {bucket!r} holds {len(ordered)} candidates, fewer than the requested {count}"
        )
    drawn = random.Random(f"{seed}:{bucket}").sample(ordered, count)
    return sorted(drawn)


def _phash_signature(receipt: Mapping[str, Any], task_name: str) -> tuple[int, ...]:
    """Return the 64-bit pHash variants recorded for a Stage 3 receipt."""
    phash = receipt.get("phash")
    if not isinstance(phash, dict):
        raise SubsetExportError(f"{task_name}: sources receipt has no 'phash' object")
    values: list[int] = []
    for variant in PHASH_VARIANTS:
        raw = phash.get(variant)
        if (
            not isinstance(raw, str)
            or len(raw) * 4 != PHASH_BITS
            or any(character not in "0123456789abcdefABCDEF" for character in raw)
        ):
            raise SubsetExportError(
                f"{task_name}: phash.{variant} must be {PHASH_BITS} hex bits, found {raw!r}"
            )
        values.append(int(raw, 16))
    return tuple(values)


def _minimum_phash_distance(
    signatures: Mapping[str, tuple[int, ...]],
) -> tuple[int, tuple[str, str]]:
    """Return the smallest cross-reference Hamming distance and its task pair."""
    names = sorted(signatures)
    if len(names) < 2:
        raise SubsetExportError(
            "at least two Stage 3 references are needed for a pHash distance"
        )
    best = PHASH_BITS + 1
    pair = (names[0], names[1])
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            distance = min(
                (a ^ b).bit_count() for a in signatures[left] for b in signatures[right]
            )
            if distance < best:
                best = distance
                pair = (left, right)
    return best, pair


class _Dataset:
    """The released catalog and its per-task provenance receipts."""

    def __init__(self, root: Path) -> None:
        """Load and cross-check the released dataset.

        Args:
          root: Directory holding ``catalog.jsonl`` and
            ``sources_and_licenses.jsonl``.

        Raises:
          SubsetExportError: The two manifests disagree on task identity, stage,
            or kind, or a catalog row is malformed.
        """
        self.root = root
        catalog_path = root / CATALOG_NAME
        sources_path = root / SOURCES_NAME
        for path in (catalog_path, sources_path):
            if not path.is_file():
                raise SubsetExportError(f"missing dataset manifest: {path}")
        self.catalog_sha256 = _sha256_file(catalog_path)
        self.sources_sha256 = _sha256_file(sources_path)
        tasks = _read_jsonl(catalog_path)
        receipts = _read_jsonl(sources_path)

        self.tasks: dict[str, dict[str, Any]] = {}
        for task in tasks:
            name = task.get("task_name")
            if not isinstance(name, str) or not name:
                raise SubsetExportError(f"catalog row without a task_name: {task!r}")
            if name in self.tasks:
                raise SubsetExportError(f"catalog repeats task_name {name!r}")
            self.tasks[name] = task
        self.receipts: dict[str, dict[str, Any]] = {}
        for receipt in receipts:
            name = receipt.get("task_name")
            if not isinstance(name, str) or not name:
                raise SubsetExportError(f"sources row without a task_name: {receipt!r}")
            if name in self.receipts:
                raise SubsetExportError(f"sources repeat task_name {name!r}")
            self.receipts[name] = receipt
        if self.tasks.keys() != self.receipts.keys():
            missing = sorted(self.tasks.keys() - self.receipts.keys())
            extra = sorted(self.receipts.keys() - self.tasks.keys())
            raise SubsetExportError(
                f"{CATALOG_NAME} and {SOURCES_NAME} disagree on task_name: "
                f"catalog-only={missing[:5]} sources-only={extra[:5]}"
            )

        versions = {task.get(DATASET_VERSION_KEY) for task in tasks}
        if len(versions) != 1:
            raise SubsetExportError(
                f"expected one dataset_version, found {sorted(map(str, versions))}"
            )
        self.dataset_version = next(iter(versions))
        self._validate_contract(tasks)

    def _validate_contract(self, tasks: Sequence[dict[str, Any]]) -> None:
        """Reject catalog rows that would not survive the RLinf conversion."""
        kinds: Counter[str] = Counter()
        for task in tasks:
            name = task["task_name"]
            stage = task.get("stage")
            if stage not in STAGE_DIRECTORY:
                raise SubsetExportError(
                    f"{name}: stage must be 1, 2, or 3, found {stage!r}"
                )
            reference = _require_relative_posix(
                task.get("reference_image"), f"{name}.reference_image"
            )
            if not reference.startswith(f"{STAGE_DIRECTORY[stage]}/"):
                raise SubsetExportError(
                    f"{name}: reference_image {reference!r} is outside {STAGE_DIRECTORY[stage]}/"
                )
            receipt = self.receipts[name]
            if receipt.get("stage") != stage:
                raise SubsetExportError(
                    f"{name}: sources stage {receipt.get('stage')!r} disagrees with catalog stage {stage!r}"
                )
            kind = receipt.get("kind")
            if not isinstance(kind, str):
                raise SubsetExportError(f"{name}: sources receipt has no kind")
            kinds[kind] += 1
            expected = {
                1: {"stage1"},
                2: {"stage2-procedural", "stage2-twemoji"},
                3: {"stage3"},
            }[stage]
            if stage == 2 and self.dataset_version == V2_VERSION:
                expected.add("stage2-wordmark")
            if kind not in expected:
                raise SubsetExportError(
                    f"{name}: kind {kind!r} is not valid for stage {stage}"
                )
            has_mask = (
                task.get("subject_mask") is not None
                or task.get("subject_mask_sha256") is not None
            )
            if stage == 2 and not has_mask:
                raise SubsetExportError(
                    f"{name}: Stage 2 requires subject_mask and subject_mask_sha256"
                )
            if stage in (1, 3) and has_mask:
                raise SubsetExportError(
                    f"{name}: Stage {stage} does not use a subject mask"
                )
            if stage == 2:
                _require_relative_posix(
                    task.get("subject_mask"), f"{name}.subject_mask"
                )
                if self.dataset_version == V2_VERSION and (
                    receipt.get("background") != "paper"
                    or receipt.get("layered") is not False
                ):
                    raise SubsetExportError(f"{name}: v2 Stage 2 requires plain paper")
            if (
                kind == "stage1"
                and receipt.get("subset") not in STAGE1_SUBSET_ALLOCATION
            ):
                raise SubsetExportError(
                    f"{name}: unknown Stage 1 subset {receipt.get('subset')!r}"
                )
            if (
                kind == "stage2-procedural"
                and receipt.get("background") not in STAGE2_PROCEDURAL_BACKGROUND
            ):
                raise SubsetExportError(
                    f"{name}: unknown Stage 2 background {receipt.get('background')!r}"
                )
            if (
                kind == "stage2-twemoji"
                and receipt.get("family") not in TWEMOJI_FAMILIES
            ):
                raise SubsetExportError(
                    f"{name}: Stage 2 Twemoji family {receipt.get('family')!r} is not whitelisted"
                )
            if stage == 3:
                void = _phash_signature(receipt, name)
                if len(void) != len(PHASH_VARIANTS):
                    raise SubsetExportError(f"{name}: incomplete pHash signature")
        self.kinds = dict(kinds)

    def stage3_still_life_backdrop(self, name: str) -> str:
        """Return the backdrop stratum of a Stage 3 still life.

        Args:
          name: Stage 3 still-life task name.

        Returns:
          ``plain_backdrop`` for a shot on a plain/studio backdrop, else
          ``full_scene``.
        """
        ratio = self.receipts[name].get("rgb_non_blank_ratio")
        if not isinstance(ratio, (int, float)) or isinstance(ratio, bool):
            raise SubsetExportError(
                f"{name}: sources receipt has no numeric rgb_non_blank_ratio"
            )
        if ratio < STILL_LIFE_PLAIN_BACKDROP_MAX_NON_BLANK:
            return "plain_backdrop"
        return "full_scene"


def _stage1_selection(dataset: _Dataset, seed: int) -> list[str]:
    """Stratify the 400 Stage 1 tasks by ``subset`` and draw the 200-task subset."""
    buckets: dict[str, list[str]] = {subset: [] for subset in STAGE1_SUBSET_ALLOCATION}
    for name, receipt in dataset.receipts.items():
        if receipt["kind"] == "stage1":
            buckets[receipt["subset"]].append(name)
    selected: list[str] = []
    for subset in sorted(STAGE1_SUBSET_ALLOCATION):
        selected.extend(
            _sample(
                buckets[subset],
                STAGE1_SUBSET_ALLOCATION[subset],
                seed,
                f"stage1:{subset}",
            )
        )
    return selected


def _stage2_procedural_selection(dataset: _Dataset, seed: int) -> list[str]:
    """Draw 100 procedural tasks covering all 23 families with a balanced background."""
    families: dict[str, dict[str, list[str]]] = {}
    for name, receipt in dataset.receipts.items():
        if receipt["kind"] != "stage2-procedural":
            continue
        families.setdefault(receipt["family"], {}).setdefault(
            receipt["background"], []
        ).append(name)

    family_weights = {
        family: sum(len(v) for v in groups.values())
        for family, groups in families.items()
    }
    family_quota = _allocate(
        family_weights,
        STAGE2_PROCEDURAL_COUNT,
        minimum=1,
        tie_order=_seeded_order(family_weights, seed, "stage2-procedural:family"),
        label="stage2-procedural family quota",
    )

    paper_avail = {
        family: len(groups.get("paper", [])) for family, groups in families.items()
    }
    paper_quota: dict[str, int] = {}
    shortfall = STAGE2_PROCEDURAL_BACKGROUND["paper"]
    for family in sorted(families):
        share = family_quota[family] * paper_avail[family] / family_weights[family]
        paper_quota[family] = min(paper_avail[family], family_quota[family], int(share))
        shortfall -= paper_quota[family]
    rank = {
        family: index
        for index, family in enumerate(
            _seeded_order(families, seed, "stage2-procedural:background")
        )
    }

    def _remainder(family: str) -> float:
        return family_quota[family] * paper_avail[family] / family_weights[
            family
        ] - int(family_quota[family] * paper_avail[family] / family_weights[family])

    while shortfall > 0:
        moved = False
        for family in sorted(
            families, key=lambda item: (-_remainder(item), rank[item])
        ):
            if shortfall == 0:
                break
            ceiling = min(paper_avail[family], family_quota[family])
            if paper_quota[family] < ceiling:
                paper_quota[family] += 1
                shortfall -= 1
                moved = True
        if not moved:
            raise SubsetExportError(
                "stage2-procedural: cannot reach "
                f"{STAGE2_PROCEDURAL_BACKGROUND['paper']} plain-paper selections"
            )
    if shortfall != 0:
        raise SubsetExportError(
            f"stage2-procedural: background allocation is off by {-shortfall}"
        )

    selected: list[str] = []
    for family in sorted(families):
        quota = family_quota[family]
        plain = paper_quota[family]
        layers = quota - plain
        if layers > len(families[family].get("two-layer", [])):
            raise SubsetExportError(
                f"stage2-procedural: family {family!r} holds "
                f"{len(families[family].get('two-layer', []))} two-layer items, needs {layers}"
            )
        selected.extend(
            _sample(
                families[family].get("paper", []),
                plain,
                seed,
                f"stage2-procedural:paper:{family}",
            )
        )
        selected.extend(
            _sample(
                families[family].get("two-layer", []),
                layers,
                seed,
                f"stage2-procedural:two-layer:{family}",
            )
        )
    return selected


def _stage2_twemoji_selection(dataset: _Dataset, seed: int) -> list[str]:
    """Draw 100 Twemoji tasks so all 9 whitelisted families appear."""
    buckets: dict[str, list[str]] = {family: [] for family in TWEMOJI_FAMILIES}
    for name, receipt in dataset.receipts.items():
        if receipt["kind"] == "stage2-twemoji":
            buckets[receipt["family"]].append(name)
    weights = {family: len(buckets[family]) for family in TWEMOJI_FAMILIES}
    quota = _allocate(
        weights,
        STAGE2_TWEMOJI_COUNT,
        minimum=1,
        tie_order=_seeded_order(weights, seed, "stage2-twemoji"),
        label="stage2-twemoji family quota",
    )
    selected: list[str] = []
    for family in sorted(TWEMOJI_FAMILIES):
        selected.extend(
            _sample(buckets[family], quota[family], seed, f"stage2-twemoji:{family}")
        )
    return selected


def _stage3_selection(dataset: _Dataset, seed: int) -> list[str]:
    """Draw 200 Stage 3 tasks, sub-stratifying still life by backdrop."""
    buckets: dict[str, dict[str, list[str]]] = {
        category: {} for category in STAGE3_ALLOCATION
    }
    for name, receipt in dataset.receipts.items():
        if receipt["kind"] != "stage3":
            continue
        for category, source_category in STAGE3_SOURCE_CATEGORY.items():
            if receipt.get("category") != source_category:
                continue
            if not name.startswith(STAGE3_TASK_PREFIX[category]):
                raise SubsetExportError(
                    f"{name}: category {source_category!r} does not match the "
                    f"{STAGE3_TASK_PREFIX[category]!r} prefix"
                )
            key = (
                dataset.stage3_still_life_backdrop(name)
                if category == "still_life"
                else "all"
            )
            buckets[category].setdefault(key, []).append(name)

    selected: list[str] = []
    for category in ("landscape", "architecture", "still_life"):
        if category != "still_life":
            selected.extend(
                _sample(
                    buckets[category].get("all", []),
                    STAGE3_ALLOCATION[category],
                    seed,
                    f"stage3:{category}",
                )
            )
            continue
        available = {key: len(value) for key, value in buckets[category].items()}
        quota = _allocate(
            available,
            STAGE3_ALLOCATION[category],
            minimum=1,
            tie_order=_seeded_order(available, seed, "stage3:still_life:backdrop"),
            label="stage3 still-life backdrop quota",
        )
        for key in sorted(quota):
            selected.extend(
                _sample(
                    buckets[category].get(key, []),
                    quota[key],
                    seed,
                    f"stage3:still_life:{key}",
                )
            )
    return selected


def _eval_selection(
    dataset: _Dataset,
    seed: int,
    count_per_stage: int,
    stage1: Sequence[str],
    stage2_procedural: Sequence[str],
    stage2_twemoji: Sequence[str],
    stage3: Sequence[str],
) -> list[str]:
    """Draw the deterministic evaluation subset from the 600-task selection."""
    if count_per_stage < 1:
        raise SubsetExportError(
            f"--eval-count-per-stage must be positive, found {count_per_stage}"
        )
    selected: list[str] = []

    subset_buckets: dict[str, list[str]] = {}
    for name in stage1:
        subset_buckets.setdefault(dataset.receipts[name]["subset"], []).append(name)
    weights = {subset: len(names) for subset, names in subset_buckets.items()}
    quota = _allocate(
        weights,
        count_per_stage,
        minimum=1,
        tie_order=_seeded_order(weights, seed, "eval:stage1"),
        label="eval stage1 subset quota",
    )
    for subset in sorted(quota):
        selected.extend(
            _sample(
                subset_buckets[subset], quota[subset], seed, f"eval:stage1:{subset}"
            )
        )

    procedural_buckets: dict[str, list[str]] = {}
    for name in stage2_procedural:
        procedural_buckets.setdefault(dataset.receipts[name]["background"], []).append(
            name
        )
    procedural_total = count_per_stage // 2
    procedural_quota = _allocate(
        {key: len(value) for key, value in procedural_buckets.items()},
        procedural_total,
        minimum=1 if procedural_total >= 2 else 0,
        tie_order=_seeded_order(procedural_buckets, seed, "eval:stage2:background"),
        label="eval stage2 procedural background quota",
    )
    for background in sorted(procedural_quota):
        selected.extend(
            _sample(
                procedural_buckets[background],
                procedural_quota[background],
                seed,
                f"eval:stage2:procedural:{background}",
            )
        )

    twemoji_buckets: dict[str, list[str]] = {}
    for name in stage2_twemoji:
        twemoji_buckets.setdefault(dataset.receipts[name]["family"], []).append(name)
    twemoji_total = count_per_stage - procedural_total
    picked_twemoji: list[str] = []
    for family in sorted(twemoji_buckets):
        if twemoji_total == 0:
            break
        picked_twemoji.extend(
            _sample(twemoji_buckets[family], 1, seed, f"eval:stage2:twemoji:{family}")
        )
        twemoji_total -= 1
    if twemoji_total > 0:
        picked = set(picked_twemoji)
        remaining = [
            name
            for family in sorted(twemoji_buckets)
            for name in twemoji_buckets[family]
            if name not in picked
        ]
        picked_twemoji.extend(
            _sample(remaining, twemoji_total, seed, "eval:stage2:twemoji:extra")
        )
    selected.extend(picked_twemoji)

    category_buckets: dict[str, list[str]] = {}
    for name in stage3:
        receipt = dataset.receipts[name]
        for category, source_category in STAGE3_SOURCE_CATEGORY.items():
            if receipt.get("category") == source_category:
                category_buckets.setdefault(category, []).append(name)
    category_total = count_per_stage
    category_quota = _allocate(
        {key: len(value) for key, value in category_buckets.items()},
        category_total,
        minimum=1,
        tie_order=_seeded_order(category_buckets, seed, "eval:stage3:category"),
        label="eval stage3 category quota",
    )
    still_total = category_quota["still_life"]

    for category in ("landscape", "architecture"):
        selected.extend(
            _sample(
                category_buckets[category],
                category_quota[category],
                seed,
                f"eval:stage3:{category}",
            )
        )

    backdrop_buckets: dict[str, list[str]] = {}
    for name in category_buckets["still_life"]:
        backdrop_buckets.setdefault(
            dataset.stage3_still_life_backdrop(name), []
        ).append(name)

    def _ratio(name: str) -> float:
        return float(dataset.receipts[name]["rgb_non_blank_ratio"])

    picked_still_life: list[str] = []
    if still_total >= 2:
        plain_pool = backdrop_buckets.get("plain_backdrop", [])
        scene_pool = backdrop_buckets.get("full_scene", [])
        if not plain_pool or not scene_pool:
            raise SubsetExportError(
                "eval stage3: the selection needs one plain-backdrop and one full-scene "
                f"still life, found {len(plain_pool)} plain and {len(scene_pool)} scene"
            )
        # The whitest candidate proves a genuine studio/plain backdrop, the most
        # filled one proves a real-scene still life.
        picked_still_life.append(min(plain_pool, key=lambda name: (_ratio(name), name)))
        picked_still_life.append(max(scene_pool, key=lambda name: (_ratio(name), name)))
    spare = [
        name
        for name in category_buckets["still_life"]
        if name not in set(picked_still_life)
    ]
    still_total = max(0, still_total - len(picked_still_life))
    if still_total:
        picked_still_life.extend(
            _sample(spare, still_total, seed, "eval:stage3:still_life:extra")
        )
    selected.extend(picked_still_life)
    return selected


def _ordered(
    dataset: _Dataset,
    stage1: Sequence[str],
    stage2_procedural: Sequence[str],
    stage2_twemoji: Sequence[str],
    stage3: Sequence[str],
) -> list[str]:
    """Return the 600 task names in the documented manifest order."""
    stage1_subsets = {name: dataset.receipts[name]["subset"] for name in stage1}
    ordered_stage1 = sorted(stage1, key=lambda name: (stage1_subsets[name], name))
    families = {name: dataset.receipts[name]["family"] for name in stage2_procedural}
    ordered_procedural = sorted(
        stage2_procedural, key=lambda name: (families[name], name)
    )
    twemoji_families = {
        name: dataset.receipts[name]["family"] for name in stage2_twemoji
    }
    ordered_twemoji = sorted(
        stage2_twemoji, key=lambda name: (twemoji_families[name], name)
    )
    categories = {name: dataset.receipts[name]["category"] for name in stage3}
    order = {
        value: index
        for index, value in enumerate(("landscape", "architecture", "still-life"))
    }
    ordered_stage3 = sorted(stage3, key=lambda name: (order[categories[name]], name))
    return [*ordered_stage1, *ordered_procedural, *ordered_twemoji, *ordered_stage3]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write rows as JSONL with a fixed key order and LF newlines.

    Args:
      path: Destination file.
      rows: Objects to serialize, one per line.

    Returns:
      The SHA-256 of the written bytes.
    """
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    data = payload.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, data: Mapping[str, Any]) -> str:
    """Write an indented JSON object with a trailing newline and return its SHA-256."""
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    encoded = payload.encode("utf-8")
    path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def _stratified(
    names: Sequence[str],
    receipts: Mapping[str, dict[str, Any]],
    field: str,
    count: int,
    seed: int,
    label: str,
) -> list[str]:
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(receipts[name][field], []).append(name)
    quotas = _allocate(
        {group: len(members) for group, members in groups.items()},
        count,
        minimum=int(count >= len(groups)),
        tie_order=_seeded_order(groups, seed, label),
        label=label,
    )
    return [
        name
        for group in sorted(groups)
        for name in _sample(groups[group], quotas[group], seed, f"{label}:{group}")
    ]


def _v2_selection(
    dataset: _Dataset, seed: int
) -> tuple[dict[int, list[str]], list[str]]:
    receipts = dataset.receipts

    def members(field: str, value: str) -> list[str]:
        return [name for name, row in receipts.items() if row.get(field) == value]

    def anchored(
        pool: Sequence[str], field: str, values: Sequence[str], count: int, label: str
    ) -> list[str]:
        anchors = [
            _sample(
                [name for name in pool if receipts[name].get(field) == value],
                1,
                seed,
                f"{label}:{value}",
            )[0]
            for value in values
        ]
        return anchors + _sample(
            [name for name in pool if name not in anchors],
            count - len(anchors),
            seed,
            label,
        )

    if dataset.kinds != {
        "stage1": 400,
        "stage2-procedural": 210,
        "stage2-twemoji": 250,
        "stage2-wordmark": 40,
        "stage3": 400,
    }:
        raise SubsetExportError(f"Unexpected v2 task counts: {dataset.kinds}")
    basics = {key: members("subset", key) for key in STAGE1_SUBSET_ALLOCATION}
    if [len(group) for group in basics.values()] != [65, 55, 70, 70, 75, 65]:
        raise SubsetExportError("Unexpected v2 Stage 1 family counts")
    words = [
        name for name in basics["1F"] if receipts[name].get("family") == "wordmark"
    ]
    glyphs = [
        name
        for name in basics["1F"]
        if receipts[name].get("family") in {"letter", "digit"}
    ]
    if (len(words), len(glyphs)) != (30, 35):
        raise SubsetExportError("Stage 1 1F must have 30 project words and 35 glyphs")
    primary = {
        key: _sample(basics[key], count, seed, f"v2:stage1:{key}")
        for key, count in STAGE1_SUBSET_ALLOCATION.items()
        if key != "1F"
    }
    words = anchored(words, "text", ("无问", "RPent"), 15, "v2:stage1:words")
    glyphs = _sample(glyphs, 17, seed, "v2:stage1:glyphs")
    stage1 = [name for names in primary.values() for name in names] + glyphs + words
    eval1 = (
        [
            name
            for key, names in primary.items()
            for name in _sample(
                names, 2 if key in {"1A", "1C"} else 1, seed, f"v2:eval:{key}"
            )
        ]
        + _sample(glyphs, 1, seed, "v2:eval:glyph")
        + words[:2]
    )

    procedural = _stratified(
        members("kind", "stage2-procedural"),
        receipts,
        "family",
        80,
        seed,
        "v2:stage2:procedural",
    )
    twemoji = _stage2_twemoji_selection(dataset, seed)
    marks = anchored(
        members("kind", "stage2-wordmark"),
        "text",
        ("具身", "RLinf"),
        20,
        "v2:stage2:wordmarks",
    )
    stage2 = procedural + twemoji + marks
    eval2 = (
        _stratified(procedural, receipts, "family", 4, seed, "v2:eval:procedural")
        + _stratified(twemoji, receipts, "family", 4, seed, "v2:eval:twemoji")
        + marks[:2]
    )

    photos = {key: members("v2_category", key) for key in ("A", "B", "C")}
    if [len(group) for group in photos.values()] != [140, 140, 120]:
        raise SubsetExportError("Unexpected v2 Stage 3 category counts")
    art = anchored(photos["A"], "eval_anchor", ("starry-night",), 70, "v2:stage3:art")
    landmarks = anchored(
        photos["B"],
        "eval_anchor",
        ("bird-nest", "spring-bamboo"),
        2,
        "v2:stage3:landmarks",
    )
    skyline = [
        name for name in photos["B"] if receipts[name].get("v2_subtype") == "skyline"
    ]
    single = [
        name
        for name in photos["B"]
        if receipts[name].get("v2_subtype") == "single-landmark"
    ]
    if len(skyline) > 35 or len(skyline) + len(single) != len(photos["B"]):
        raise SubsetExportError("Unexpected v2 Stage 3 landmark subtypes")
    occupied = len(set(landmarks).intersection(skyline))
    extra_skylines = max(0, min(17, round(len(skyline) / 2)) - occupied)
    landmarks += _sample(
        [name for name in single if name not in landmarks],
        68 - extra_skylines,
        seed,
        "v2:stage3:single",
    )
    landmarks += _sample(
        [name for name in skyline if name not in landmarks],
        extra_skylines,
        seed,
        "v2:stage3:skyline",
    )
    nature = _stratified(
        photos["C"], receipts, "v2_subtype", 60, seed, "v2:stage3:nature"
    )
    stage3 = art + landmarks + nature
    eval3 = (
        art[:1]
        + _sample(art[1:], 3, seed, "v2:eval:art")
        + landmarks[:2]
        + _sample(
            [name for name in landmarks[2:] if name in single],
            1,
            seed,
            "v2:eval:landmark",
        )
        + _stratified(nature, receipts, "v2_subtype", 3, seed, "v2:eval:nature")
    )
    return {1: stage1, 2: stage2, 3: stage3}, eval1 + eval2 + eval3


def _export_v2(
    dataset: _Dataset, out_dir: Path, seed: int, eval_count: int
) -> dict[str, Any]:
    if eval_count != 10:
        raise SubsetExportError("The v2 evaluation requires 10 tasks per stage")
    audit = dataset.root / "stage3-audit" / "stage3-human-review.jsonl"
    if not audit.is_file():
        raise SubsetExportError("Missing v2 Stage 3 human review ledger")
    ledger = _read_jsonl(audit)
    photos = {
        name: row["reference_sha256"]
        for name, row in dataset.tasks.items()
        if row["stage"] == 3
    }
    approved = {
        row["task_name"]: row["reference_sha256"]
        for row in ledger
        if row.get("status") == "accepted"
        and row.get("reviewer")
        and row.get("reviewed_utc")
    }
    if len(ledger) != 400 or len(approved) != 400 or approved != photos:
        raise SubsetExportError(
            "v2 subset export requires human approval of all 400 references"
        )
    blocks, evaluation = _v2_selection(dataset, seed)
    selected = [name for names in blocks.values() for name in names]
    if (
        len(selected) != 600
        or len(set(selected)) != 600
        or len(set(evaluation)) != 30
        or not set(evaluation).issubset(selected)
        or Counter(dataset.tasks[name]["stage"] for name in evaluation)
        != {1: 10, 2: 10, 3: 10}
    ):
        raise SubsetExportError(
            "v2 selected manifests do not match the requested stratification"
        )
    signatures = {
        name: _phash_signature(dataset.receipts[name], name) for name in photos
    }
    distance, pair = _minimum_phash_distance(signatures)
    if distance < MIN_CROSS_REFERENCE_PHASH_DISTANCE:
        raise SubsetExportError(
            f"v2 Stage 3 pHash distance {distance} below 12: {pair}"
        )
    verified: dict[str, Any] = {
        "files_verified": 0,
        "mismatches": 0,
        "bytes_hashed": 0,
        "by_field": {},
    }
    for name in selected:
        task = dataset.tasks[name]
        fields = {"reference_image": "reference_sha256"}
        if task["stage"] == 2:
            fields["subject_mask"] = "subject_mask_sha256"
        for field, digest in fields.items():
            _verify_image(
                dataset.root,
                task.get(field),
                task.get(digest),
                f"{name}.{field}",
                f"{name}.{digest}",
                field,
                verified,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    files = {CATALOG_600_NAME: selected, EVAL_NAME: evaluation}
    files.update({STAGE_FILE_NAMES[stage]: names for stage, names in blocks.items()})
    receipts = dataset.receipts
    summary = {
        "dataset_version": dataset.dataset_version,
        "catalog_sha256": dataset.catalog_sha256,
        "sources_and_licenses_sha256": dataset.sources_sha256,
        "stage3_human_review_sha256": _sha256_file(audit),
        "seed": seed,
        "counts": {"catalog_600": len(selected), "eval_ds_flash_30": len(evaluation)},
        "stage1_subsets": dict(Counter(receipts[name]["subset"] for name in blocks[1])),
        "stage1_project_words": sum(
            receipts[name].get("family") == "wordmark" for name in blocks[1]
        ),
        "stage2_kinds": dict(Counter(receipts[name]["kind"] for name in blocks[2])),
        "stage3_categories": dict(
            Counter(receipts[name]["v2_category"] for name in blocks[3])
        ),
        "stage3_subtypes": dict(
            Counter(receipts[name]["v2_subtype"] for name in blocks[3])
        ),
        "stage3_cross_reference_phash_minimum": distance,
        "verification": verified,
        "eval_task_names": evaluation,
        "files": {
            "rows": {file: len(names) for file, names in files.items()},
            "sha256": {
                file: _write_jsonl(
                    out_dir / file, [dataset.tasks[name] for name in names]
                )
                for file, names in files.items()
            },
        },
    }
    _write_json(out_dir / SUMMARY_NAME, summary)
    return summary


def export_subset(
    dataset_root: Path,
    out_dir: Path,
    *,
    seed: int = 107,
    eval_count_per_stage: int = 10,
) -> dict[str, Any]:
    """Export the 600-task subset, the 30-task eval set, and their summary.

    Args:
      dataset_root: Released RoboPaint dataset directory.
      out_dir: Directory that receives the manifests; created when absent.
      seed: Sampling seed.
      eval_count_per_stage: Evaluation tasks drawn from each stage.

    Returns:
      The summary object that was written to ``subset_600_summary.json``.

    Raises:
      SubsetExportError: The dataset cannot satisfy the requested allocation, or
        a selected image disagrees with its recorded SHA-256.
    """
    dataset_root = Path(dataset_root)
    out_dir = Path(out_dir)
    if not dataset_root.is_dir():
        raise SubsetExportError(f"--dataset-root is not a directory: {dataset_root}")
    dataset = _Dataset(dataset_root)
    if dataset.dataset_version == V2_VERSION:
        return _export_v2(dataset, out_dir, seed, eval_count_per_stage)
    LOGGER.info(
        "loaded %s: %d tasks (catalog_sha256=%s)",
        dataset.dataset_version,
        len(dataset.tasks),
        dataset.catalog_sha256,
    )

    stage1 = _stage1_selection(dataset, seed)
    stage2_procedural = _stage2_procedural_selection(dataset, seed)
    stage2_twemoji = _stage2_twemoji_selection(dataset, seed)
    stage3 = _stage3_selection(dataset, seed)
    selected = [*stage1, *stage2_procedural, *stage2_twemoji, *stage3]
    if len(selected) != len(set(selected)):
        duplicates = [name for name, count in Counter(selected).items() if count > 1]
        raise SubsetExportError(f"selection repeats task names: {duplicates[:5]}")

    ledger: dict[str, Any] = {
        "files_verified": 0,
        "mismatches": 0,
        "bytes_hashed": 0,
        "by_field": {},
    }
    for name in sorted(selected):
        task = dataset.tasks[name]
        _verify_image(
            dataset_root,
            task.get("reference_image"),
            task.get("reference_sha256"),
            f"{name}.reference_image",
            f"{name}.reference_sha256",
            "reference_image",
            ledger,
        )
        if task["stage"] == 2:
            _verify_image(
                dataset_root,
                task.get("subject_mask"),
                task.get("subject_mask_sha256"),
                f"{name}.subject_mask",
                f"{name}.subject_mask_sha256",
                "subject_mask",
                ledger,
            )
    LOGGER.info(
        "verified %d files (%d references, %d masks) against recorded SHA-256",
        ledger["files_verified"],
        ledger["by_field"].get("reference_image", 0),
        ledger["by_field"].get("subject_mask", 0),
    )

    ordered = _ordered(dataset, stage1, stage2_procedural, stage2_twemoji, stage3)
    eval_names = _eval_selection(
        dataset,
        seed,
        eval_count_per_stage,
        stage1,
        stage2_procedural,
        stage2_twemoji,
        stage3,
    )
    eval_ordered = _ordered(
        dataset,
        [name for name in eval_names if dataset.receipts[name]["kind"] == "stage1"],
        [
            name
            for name in eval_names
            if dataset.receipts[name]["kind"] == "stage2-procedural"
        ],
        [
            name
            for name in eval_names
            if dataset.receipts[name]["kind"] == "stage2-twemoji"
        ],
        [name for name in eval_names if dataset.receipts[name]["kind"] == "stage3"],
    )

    stage_blocks = {
        1: _ordered(dataset, stage1, [], [], []),
        2: _ordered(dataset, [], stage2_procedural, stage2_twemoji, []),
        3: _ordered(dataset, [], [], [], stage3),
    }
    if [name for block in stage_blocks.values() for name in block] != ordered:
        raise SubsetExportError(
            "per-stage manifests do not concatenate to the catalog order"
        )
    if set(stage_blocks[1]) & set(stage_blocks[2]) or set(stage_blocks[2]) & set(
        stage_blocks[3]
    ):
        raise SubsetExportError("per-stage manifests overlap")
    if set(stage_blocks[1]) | set(stage_blocks[2]) | set(stage_blocks[3]) != set(
        ordered
    ):
        raise SubsetExportError("per-stage manifests do not cover the selected subset")

    stage3_signatures = {
        name: _phash_signature(dataset.receipts[name], name) for name in stage3
    }
    pool_signatures = {
        name: _phash_signature(receipt, name)
        for name, receipt in dataset.receipts.items()
        if receipt["kind"] == "stage3"
    }
    selected_min, selected_pair = _minimum_phash_distance(stage3_signatures)
    pool_min, pool_pair = _minimum_phash_distance(pool_signatures)
    if selected_min < MIN_CROSS_REFERENCE_PHASH_DISTANCE:
        raise SubsetExportError(
            f"Stage 3 selection has a cross-reference pHash distance of {selected_min} "
            f"between {selected_pair}, below the required {MIN_CROSS_REFERENCE_PHASH_DISTANCE}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}
    file_rows: dict[str, int] = {}
    file_hashes[CATALOG_600_NAME] = _write_jsonl(
        out_dir / CATALOG_600_NAME, [dataset.tasks[name] for name in ordered]
    )
    file_rows[CATALOG_600_NAME] = len(ordered)
    for stage, file_name in STAGE_FILE_NAMES.items():
        file_hashes[file_name] = _write_jsonl(
            out_dir / file_name, [dataset.tasks[name] for name in stage_blocks[stage]]
        )
        file_rows[file_name] = len(stage_blocks[stage])
    file_hashes[EVAL_NAME] = _write_jsonl(
        out_dir / EVAL_NAME, [dataset.tasks[name] for name in eval_ordered]
    )
    file_rows[EVAL_NAME] = len(eval_ordered)

    def _breakdown(names: Sequence[str], key: str) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for name in names:
            values = dataset.receipts[name].get(key)
            counts[str(values)] += 1
        return dict(sorted(counts.items()))

    eval_still_life = [
        name
        for name in eval_ordered
        if dataset.receipts[name]["kind"] == "stage3"
        and dataset.receipts[name].get("category")
        == STAGE3_SOURCE_CATEGORY["still_life"]
    ]
    eval_roles = {
        name: dataset.stage3_still_life_backdrop(name) for name in eval_still_life
    }
    summary: dict[str, Any] = {
        "dataset_version": dataset.dataset_version,
        "seed": seed,
        "eval_count_per_stage": eval_count_per_stage,
        "dataset_root": str(dataset_root.resolve()),
        "out_dir": str(out_dir.resolve()),
        "python_version": sys.version.split()[0],
        "generation_command": " ".join([sys.executable, *sys.argv]),
        "source_catalog_sha256": dataset.catalog_sha256,
        "source_sources_and_licenses_sha256": dataset.sources_sha256,
        "source_task_count": len(dataset.tasks),
        "source_kind_counts": dataset.kinds,
        "counts": {
            "catalog_600": len(ordered),
            "stage1_200": len(stage_blocks[1]),
            "stage2_200": len(stage_blocks[2]),
            "stage3_200": len(stage_blocks[3]),
            "stage2_procedural": len(stage2_procedural),
            "stage2_twemoji": len(stage2_twemoji),
            "eval_ds_flash_30": len(eval_ordered),
        },
        "catalog_600_row_order": (
            "stage1 (subset 1A..1F, task_name ascending), stage2 procedural "
            "(family ascending, task_name ascending), stage2 twemoji (family ascending, "
            "task_name ascending), stage3 (landscape, architecture, still_life; task_name ascending)"
        ),
        "catalog_600_task_names": ordered,
        "stage1_subsets": _breakdown(stage_blocks[1], "subset"),
        "stage2_procedural_background": _breakdown(stage2_procedural, "background"),
        "stage2_procedural_families": _breakdown(stage2_procedural, "family"),
        "stage2_twemoji_families": _breakdown(stage2_twemoji, "family"),
        "stage3_categories": _breakdown(stage_blocks[3], "category"),
        "stage3_still_life_backdrops": dict(
            sorted(
                Counter(
                    dataset.stage3_still_life_backdrop(name)
                    for name in stage_blocks[3]
                    if dataset.receipts[name].get("category")
                    == STAGE3_SOURCE_CATEGORY["still_life"]
                ).items()
            )
        ),
        "set_relations": {
            "catalog_600_equals_union": True,
            "stage_manifests_disjoint": True,
            "eval_is_subset_of_catalog_600": set(eval_ordered) <= set(ordered),
            "eval_stage1": len(
                [name for name in eval_ordered if dataset.tasks[name]["stage"] == 1]
            ),
            "eval_stage2": len(
                [name for name in eval_ordered if dataset.tasks[name]["stage"] == 2]
            ),
            "eval_stage3": len(
                [name for name in eval_ordered if dataset.tasks[name]["stage"] == 3]
            ),
        },
        "eval_ds_flash_30": {
            "task_names": eval_ordered,
            "stage1_subsets": _breakdown(
                [
                    name
                    for name in eval_ordered
                    if dataset.receipts[name]["kind"] == "stage1"
                ],
                "subset",
            ),
            "stage2_procedural_background": _breakdown(
                [
                    name
                    for name in eval_ordered
                    if dataset.receipts[name]["kind"] == "stage2-procedural"
                ],
                "background",
            ),
            "stage2_twemoji_families": _breakdown(
                [
                    name
                    for name in eval_ordered
                    if dataset.receipts[name]["kind"] == "stage2-twemoji"
                ],
                "family",
            ),
            "stage3_categories": _breakdown(
                [
                    name
                    for name in eval_ordered
                    if dataset.receipts[name]["kind"] == "stage3"
                ],
                "category",
            ),
            "tasks": [
                {
                    "task_name": name,
                    "stage": dataset.tasks[name]["stage"],
                    "kind": dataset.receipts[name]["kind"],
                    "subset": dataset.receipts[name].get("subset"),
                    "family": dataset.receipts[name].get("family"),
                    "background": dataset.receipts[name].get("background"),
                    "category": dataset.receipts[name].get("category"),
                    "rgb_non_blank_ratio": dataset.receipts[name].get(
                        "rgb_non_blank_ratio"
                    ),
                    "still_life_role": eval_roles.get(name),
                    "reference_image": dataset.tasks[name]["reference_image"],
                }
                for name in eval_ordered
            ],
        },
        "verification": {
            "files_verified": ledger["files_verified"],
            "reference_images_verified": ledger["by_field"].get("reference_image", 0),
            "subject_masks_verified": ledger["by_field"].get("subject_mask", 0),
            "sha256_mismatches": ledger["mismatches"],
            "path_safety_failures": 0,
            "bytes_hashed": ledger["bytes_hashed"],
        },
        "stage3_still_life_backdrop_ratios": sorted(
            (
                {
                    "task_name": name,
                    "rgb_non_blank_ratio": dataset.receipts[name][
                        "rgb_non_blank_ratio"
                    ],
                }
                for name in stage_blocks[3]
                if dataset.receipts[name].get("category")
                == STAGE3_SOURCE_CATEGORY["still_life"]
                and dataset.stage3_still_life_backdrop(name) == "plain_backdrop"
            ),
            key=lambda row: (row["rgb_non_blank_ratio"], row["task_name"]),
        ),
        "stage3_phash": {
            "algorithm": (
                "64-bit pHash: grayscale 32x32 Lanczos downsample, orthonormal 8x8 DCT-II, "
                "bits are the coefficients above the median of the 63 non-DC coefficients"
            ),
            "implementation_source": (
                "phash values recorded per task in sources_and_licenses.jsonl, produced by "
                "tools/rl/jobs/curate_robopaint_photos.py::_phash (PIL/numpy/scipy); "
                "distance criterion from tools/rl/jobs/revise_robopaint_photos.py::_check_revised_hashes "
                "(min over the 16 variant pairs of (a ^ b).bit_count())"
            ),
            "variants": list(PHASH_VARIANTS),
            "required_minimum": MIN_CROSS_REFERENCE_PHASH_DISTANCE,
            "selected_200_min_distance": selected_min,
            "selected_200_min_pair": list(selected_pair),
            "released_stage3_pool_size": len(pool_signatures),
            "released_stage3_pool_min_distance": pool_min,
            "released_stage3_pool_min_pair": list(pool_pair),
        },
        "criteria": {
            "stage1_stratification": (
                "subset field of sources_and_licenses.jsonl; quotas 1A=33, 1B=27, 1C=35, "
                "1D=35, 1E=38, 1F=32"
            ),
            "stage2_background": (
                "background field of sources_and_licenses.jsonl: 'paper' is a plain paper "
                "backdrop, 'two-layer' is a fully painted two-layer backdrop. The release "
                "holds 100 paper : 150 two-layer, so the 100 procedural tasks take 40 : 60, "
                "the same ratio the 30-task eval set uses (2 : 3)"
            ),
            "stage2_twemoji": (
                "family field, restricted to the 9 whitelisted Twemoji families; the 100 "
                "tasks are split by the largest-remainder method over each family's "
                "available count, with a floor of one task per family"
            ),
            "stage3_categories": (
                "task_name prefix stage3_landscape_/stage3_architecture_/stage3_still_life_, "
                "cross-checked against the category field (still life is stored as "
                "'still-life')"
            ),
            "stage3_still_life_backdrop": (
                "rgb_non_blank_ratio < "
                f"{STILL_LIFE_PLAIN_BACKDROP_MAX_NON_BLANK} marks a shot on a plain or studio "
                "backdrop (large near-paper-white area); at or above it the photo fills the "
                "canvas. The 60 still life tasks take 8 plain_backdrop : 52 full_scene."
            ),
            "allocation_rule": (
                "quotas follow the largest-remainder method over each stratum's available "
                "count; fractional ties break on a seed-derived shuffle so no stratum is "
                "systematically favoured"
            ),
            "determinism": (
                'candidates are sorted by task_name and drawn with random.Random(f"{seed}:{bucket}"); '
                "one seed yields byte-identical outputs"
            ),
        },
        "files": {
            "rows": file_rows,
            "sha256": file_hashes,
            "summary_sha256": "not self-referential; recorded in the run evidence",
        },
    }
    _write_json(out_dir / SUMMARY_NAME, summary)
    LOGGER.info("wrote %d manifests to %s", len(file_hashes) + 1, out_dir)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the export.

    Args:
      argv: Argument vector; defaults to ``sys.argv[1:]``.

    Returns:
      Process exit code.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset-root", type=Path, required=True, help="Released RoboPaint dataset"
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="Directory for the manifests"
    )
    parser.add_argument("--seed", type=int, default=107, help="Sampling seed")
    parser.add_argument(
        "--eval-count-per-stage",
        type=int,
        default=10,
        help="Evaluation tasks drawn from each stage",
    )
    args = parser.parse_args(argv)
    try:
        summary = export_subset(
            args.dataset_root,
            args.out_dir,
            seed=args.seed,
            eval_count_per_stage=args.eval_count_per_stage,
        )
    except SubsetExportError as exc:
        LOGGER.error("subset export failed: %s", exc)
        return 2
    LOGGER.info(
        "export complete: %d tasks, %d eval tasks, files=%s",
        summary["counts"]["catalog_600"],
        summary["counts"]["eval_ds_flash_30"],
        ", ".join(sorted(summary["files"]["sha256"])),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
