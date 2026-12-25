"""
split_dataset.py — Reproducible, Stratified, Leakage-Free 70/15/15 Dataset Splitter

Features:
- Fixed random seed for reproducible splits.
- Stratified splitting preserves class balance across train / validation / test.
- Group-aware assignment keeps images sharing a `group_id` (same subject, video,
  or source collection) together in the same split to prevent leakage.
- Explicit post-split assertions guarantee zero overlapping SHA-256 hashes or
  group IDs across splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dataset.scripts.config import (
    CLASSES,
    DEFAULT_DATASET_ROOT,
    DEFAULT_SEED,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    SPLITS,
    DatasetPaths,
)

SPLIT_FIELDS = [
    "split",
    "label",
    "image_id",
    "group_id",
    "sha256",
    "original_path",
    "processed_path",
]


def _clear_split_dirs(paths: DatasetPaths) -> None:
    """Remove previously copied split images (keeping `.gitkeep` placeholders)."""
    for split_name in SPLITS:
        for label in CLASSES:
            target = paths.processed_dir / split_name / label
            target.mkdir(parents=True, exist_ok=True)
            for item in target.iterdir():
                if item.is_file() and item.name != ".gitkeep":
                    item.unlink()


def _compute_split_targets(
    total: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Dict[str, int]:
    """Allocate integer counts summing exactly to `total` matching target ratios."""
    if total == 0:
        return {"train": 0, "validation": 0, "test": 0}
    raw_train = total * train_ratio
    raw_val = total * val_ratio
    raw_test = total * test_ratio

    train_n = int(round(raw_train))
    val_n = int(round(raw_val))
    test_n = total - train_n - val_n

    # Handle tiny-sample edge cases gracefully
    if test_n < 0:
        val_n = max(0, val_n + test_n)
        test_n = total - train_n - val_n
    if total >= 3:
        if val_n == 0 and val_ratio > 0:
            val_n = 1
            train_n = max(1, train_n - 1)
            test_n = total - train_n - val_n
        if test_n == 0 and test_ratio > 0:
            test_n = 1
            train_n = max(1, train_n - 1)
    return {"train": train_n, "validation": val_n, "test": test_n}


def _assign_groups_to_splits(
    rows_for_class: List[Dict[str, str]],
    targets: Dict[str, int],
    rng: random.Random,
) -> Dict[str, List[Dict[str, str]]]:
    """
    Assign rows belonging to a class into train/validation/test while keeping
    identical `group_id` values together.
    """
    groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows_for_class:
        key = row["group_id"].strip() if row.get("group_id", "").strip() else f"__solo_{row['sha256']}"
        groups[key].append(row)

    group_items = list(groups.items())
    # Deterministic shuffle before sorting largest-first (bin-packing balance)
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: len(item[1]), reverse=True)

    assigned: Dict[str, List[Dict[str, str]]] = {s: [] for s in SPLITS}
    counts: Dict[str, int] = {s: 0 for s in SPLITS}

    for _group_key, members in group_items:
        # Choose split with largest remaining fractional/absolute deficit relative to target
        best_split = max(
            SPLITS,
            key=lambda s: (targets[s] - counts[s], targets[s], -counts[s]),
        )
        assigned[best_split].extend(members)
        counts[best_split] += len(members)

    return assigned


def _verify_no_leakage(split_rows: List[Dict[str, str]]) -> None:
    """Assert zero SHA-256 hash overlap and zero non-empty group_id overlap across splits."""
    hashes_by_split: Dict[str, set[str]] = {s: set() for s in SPLITS}
    groups_by_split: Dict[str, set[str]] = {s: set() for s in SPLITS}

    for row in split_rows:
        s = row["split"]
        hashes_by_split[s].add(row["sha256"])
        gid = (row.get("group_id") or "").strip()
        if gid:
            groups_by_split[s].add(gid)

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    for a, b in pairs:
        hash_overlap = hashes_by_split[a] & hashes_by_split[b]
        if hash_overlap:
            raise RuntimeError(
                f"Data leakage detected: {len(hash_overlap)} shared SHA-256 hash(es) between {a} and {b}."
            )
        group_overlap = groups_by_split[a] & groups_by_split[b]
        if group_overlap:
            raise RuntimeError(
                f"Group leakage detected: {len(group_overlap)} shared group_id(s) between {a} and {b}."
            )


def run_split(
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> Dict[str, Any]:
    """Perform a reproducible stratified 70/15/15 split from preprocessed manifest."""
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    paths = DatasetPaths(Path(dataset_root))
    if not paths.manifest_csv.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {paths.manifest_csv}. Run preprocess.py first."
        )

    with paths.manifest_csv.open("r", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))

    if not manifest_rows:
        raise ValueError("Preprocessed manifest is empty. Add images to dataset/raw/{real,fake}/ first.")

    paths.ensure_structure()
    _clear_split_dirs(paths)

    rng = random.Random(seed)
    by_class: Dict[str, List[Dict[str, str]]] = {label: [] for label in CLASSES}
    for row in manifest_rows:
        if row["label"] in by_class:
            by_class[row["label"]].append(row)

    # First check if any explicit non-empty group_id spans both classes (assign jointly)
    explicit_groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    solo_by_class: Dict[str, List[Dict[str, str]]] = {label: [] for label in CLASSES}

    for label in CLASSES:
        for row in by_class[label]:
            gid = (row.get("group_id") or "").strip()
            if gid:
                explicit_groups[gid].append(row)
            else:
                solo_by_class[label].append(row)

    cross_class_groups = {
        gid: rows
        for gid, rows in explicit_groups.items()
        if len({r["label"] for r in rows}) > 1
    }

    split_assignment: Dict[str, List[Dict[str, str]]] = {s: [] for s in SPLITS}
    joint_counts_by_split: Dict[str, Dict[str, int]] = {
        s: {label: 0 for label in CLASSES} for s in SPLITS
    }

    # Assign cross-class shared groups jointly so no group leaks across splits
    if cross_class_groups:
        joint_items = list(cross_class_groups.items())
        rng.shuffle(joint_items)
        joint_items.sort(key=lambda item: len(item[1]), reverse=True)
        total_joint = sum(len(v) for _, v in joint_items)
        joint_targets = _compute_split_targets(total_joint, train_ratio, val_ratio, test_ratio)
        joint_used = {s: 0 for s in SPLITS}

        for _gid, members in joint_items:
            best_split = max(
                SPLITS,
                key=lambda s: (joint_targets[s] - joint_used[s], joint_targets[s], -joint_used[s]),
            )
            split_assignment[best_split].extend(members)
            joint_used[best_split] += len(members)
            for m in members:
                joint_counts_by_split[best_split][m["label"]] += 1

    # Assign remaining rows stratified per class (keeping single-class groups intact)
    for label in CLASSES:
        remaining = list(solo_by_class[label])
        for gid, rows in explicit_groups.items():
            if gid not in cross_class_groups and rows[0]["label"] == label:
                remaining.extend(rows)

        overall_targets = _compute_split_targets(
            len(by_class[label]), train_ratio, val_ratio, test_ratio
        )
        adjusted_targets = {
            s: max(0, overall_targets[s] - joint_counts_by_split[s][label])
            for s in SPLITS
        }
        class_splits = _assign_groups_to_splits(remaining, adjusted_targets, rng)
        for s in SPLITS:
            split_assignment[s].extend(class_splits[s])

    # Copy staged files into processed/{train,validation,test}/{real,fake}/
    split_manifest_rows: List[Dict[str, str]] = []
    distribution: Dict[str, Dict[str, int]] = {
        s: {label: 0 for label in CLASSES} for s in SPLITS
    }

    for split_name in SPLITS:
        for row in split_assignment[split_name]:
            label = row["label"]
            src = paths.root / row["staged_path"]
            dst = paths.processed_dir / split_name / label / src.name
            shutil.copy2(src, dst)

            distribution[split_name][label] += 1
            split_manifest_rows.append(
                {
                    "split": split_name,
                    "label": label,
                    "image_id": row["image_id"],
                    "group_id": row.get("group_id", ""),
                    "sha256": row["sha256"],
                    "original_path": row["original_path"],
                    "processed_path": str(dst.relative_to(paths.root)),
                }
            )

    # Hard verification against data leakage across splits
    _verify_no_leakage(split_manifest_rows)

    with paths.split_manifest_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS)
        writer.writeheader()
        writer.writerows(split_manifest_rows)

    summary = {
        "seed": seed,
        "target_ratios": {
            "train": train_ratio,
            "validation": val_ratio,
            "test": test_ratio,
        },
        "total_images_split": len(split_manifest_rows),
        "distribution": distribution,
        "totals_by_split": {s: sum(distribution[s].values()) for s in SPLITS},
        "leakage_check_passed": True,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a reproducible stratified 70/15/15 dataset split.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    args = parser.parse_args()

    summary = run_split(
        dataset_root=args.dataset_root,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
