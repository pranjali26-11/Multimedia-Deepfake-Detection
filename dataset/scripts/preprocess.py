"""
preprocess.py — Modular Raw Image Validation, Deduplication, RGB Conversion & Resizing

Key guarantees:
- Never modifies or deletes files inside `dataset/raw/`.
- Validates format, integrity, and full pixel decode via Pillow.
- Detects exact duplicates (SHA-256) including cross-class conflicts (both rejected
  so conflicting labels cannot poison training or test sets).
- Optionally detects near-duplicates via 64-bit perceptual difference hash (dHash).
- Never silently discards files: every rejection is logged in `rejected_files.csv`.
- Saves clean resized RGB images to `dataset/processed/_staged/{real,fake}/` and
  writes `preprocessed_manifest.csv`, `preprocessing_summary.json`, and initial
  `normalization_config.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from dataset.scripts.config import (
    ALLOWED_PIL_FORMATS,
    ALLOWED_RAW_EXTENSIONS,
    CLASSES,
    DEFAULT_DATASET_ROOT,
    DEFAULT_INPUT_SIZE,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_OUTPUT_FORMAT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DatasetPaths,
)

MANIFEST_FIELDS = [
    "image_id",
    "label",
    "group_id",
    "original_path",
    "staged_path",
    "original_format",
    "original_mode",
    "original_width",
    "original_height",
    "processed_width",
    "processed_height",
    "sha256",
    "dhash",
]

REJECTED_FIELDS = [
    "original_path",
    "label",
    "reason",
    "detail",
    "duplicate_of",
]


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """
    Compute a 64-bit perceptual difference hash (dHash) using Pillow only.
    Useful for catching resized or re-compressed near-duplicate images.
    """
    grayscale = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(grayscale.getdata())
    bits = 0
    for row in range(hash_size):
        row_offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_offset + col] > pixels[row_offset + col + 1] else 0)
    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Return Hamming distance (differing bits) between two equal-length hex hashes."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def extract_group_id(
    file_path: Path,
    class_raw_dir: Path,
    group_by_subfolder: bool = False,
    group_regex: Optional[re.Pattern[str]] = None,
) -> str:
    """
    Determine a leakage-prevention group ID for an image.
    Priority: regex capture group -> top-level subfolder name -> empty (unique per image).
    """
    if group_regex is not None:
        match = group_regex.search(file_path.name)
        if match:
            return match.group(1) if match.lastindex else match.group(0)

    if group_by_subfolder:
        rel_parts = file_path.relative_to(class_raw_dir).parts
        if len(rel_parts) >= 2:
            return rel_parts[0]

    return ""


def _clear_staged_dir(staged_dir: Path) -> None:
    """Clear previous staged images so re-runs stay clean (never touches raw/)."""
    if staged_dir.exists():
        shutil.rmtree(staged_dir)
    for label in CLASSES:
        (staged_dir / label).mkdir(parents=True, exist_ok=True)


def run_preprocessing(
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    input_size: int = DEFAULT_INPUT_SIZE,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    dhash_threshold: int = -1,
    max_per_class: Optional[int] = None,
    group_by_subfolder: bool = False,
    group_regex_pattern: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validate, deduplicate, convert to RGB, resize, and stage raw dataset images.

    Returns a summary dictionary written to `preprocessing_summary.json`.
    """
    paths = DatasetPaths(Path(dataset_root))
    paths.ensure_structure()
    _clear_staged_dir(paths.staged_dir)

    out_fmt = output_format.lower().strip()
    if out_fmt not in {"jpg", "png"}:
        raise ValueError("output_format must be 'jpg' or 'png'.")
    pil_save_format = "JPEG" if out_fmt == "jpg" else "PNG"

    group_regex = re.compile(group_regex_pattern) if group_regex_pattern else None

    rejected_rows: List[Dict[str, str]] = []
    candidate_records: List[Dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    raw_counts: Dict[str, int] = {label: 0 for label in CLASSES}

    # Pass 1: Validate every raw file, decode metadata, and collect hashes (raw/ is read-only)
    for label in CLASSES:
        class_dir = paths.raw_dir / label
        files = sorted(
            p for p in class_dir.rglob("*") if p.is_file() and not p.name.startswith(".")
        )
        raw_counts[label] = len(files)

        for file_path in files:
            rel_display = str(file_path.relative_to(paths.root))
            ext = file_path.suffix.lower()

            if ext not in ALLOWED_RAW_EXTENSIONS:
                reason_counts["UNSUPPORTED_FORMAT"] += 1
                rejected_rows.append(
                    {
                        "original_path": rel_display,
                        "label": label,
                        "reason": "UNSUPPORTED_FORMAT",
                        "detail": f"Unsupported extension '{ext or '<none>'}'",
                        "duplicate_of": "",
                    }
                )
                continue

            try:
                file_size = file_path.stat().st_size
            except OSError as exc:
                reason_counts["CORRUPTED_IMAGE"] += 1
                rejected_rows.append(
                    {
                        "original_path": rel_display,
                        "label": label,
                        "reason": "CORRUPTED_IMAGE",
                        "detail": f"Could not stat file: {exc}",
                        "duplicate_of": "",
                    }
                )
                continue

            if file_size == 0:
                reason_counts["CORRUPTED_IMAGE"] += 1
                rejected_rows.append(
                    {
                        "original_path": rel_display,
                        "label": label,
                        "reason": "CORRUPTED_IMAGE",
                        "detail": "File is empty (0 bytes).",
                        "duplicate_of": "",
                    }
                )
                continue

            try:
                with Image.open(file_path) as img:
                    orig_format = (img.format or "").upper()
                    if orig_format not in ALLOWED_PIL_FORMATS:
                        reason_counts["UNSUPPORTED_FORMAT"] += 1
                        rejected_rows.append(
                            {
                                "original_path": rel_display,
                                "label": label,
                                "reason": "UNSUPPORTED_FORMAT",
                                "detail": f"Unsupported image content format '{orig_format or 'unknown'}'",
                                "duplicate_of": "",
                            }
                        )
                        continue
                    img.verify()

                with Image.open(file_path) as img:
                    img.load()
                    orig_mode = img.mode
                    orig_width, orig_height = img.size
                    if orig_width <= 0 or orig_height <= 0:
                        raise ValueError("Non-positive image dimensions.")
                    dhash_val = compute_dhash(img) if dhash_threshold >= 0 else ""

                sha256_val = compute_sha256(file_path)
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                reason_counts["CORRUPTED_IMAGE"] += 1
                rejected_rows.append(
                    {
                        "original_path": rel_display,
                        "label": label,
                        "reason": "CORRUPTED_IMAGE",
                        "detail": str(exc),
                        "duplicate_of": "",
                    }
                )
                continue

            group_id = extract_group_id(file_path, class_dir, group_by_subfolder, group_regex)
            candidate_records.append(
                {
                    "file_path": file_path,
                    "original_path": rel_display,
                    "label": label,
                    "group_id": group_id,
                    "original_format": orig_format,
                    "original_mode": orig_mode,
                    "original_width": orig_width,
                    "original_height": orig_height,
                    "sha256": sha256_val,
                    "dhash": dhash_val,
                }
            )

    # Pass 2: Detect cross-class exact duplicates (conflicting labels!)
    hash_to_labels: Dict[str, set[str]] = {}
    for rec in candidate_records:
        hash_to_labels.setdefault(rec["sha256"], set()).add(rec["label"])

    conflicting_hashes = {h for h, labels in hash_to_labels.items() if len(labels) > 1}

    # Pass 3: Deduplicate exact SHA-256 and optional near-duplicate dHash
    seen_hashes: Dict[str, str] = {}
    accepted_dhashes: List[Tuple[str, str, str]] = []  # (dhash, label, original_path)
    accepted_records: List[Dict[str, Any]] = []
    class_kept_counts: Dict[str, int] = {label: 0 for label in CLASSES}

    for rec in candidate_records:
        sha = rec["sha256"]
        rel_display = rec["original_path"]
        label = rec["label"]

        if sha in conflicting_hashes:
            reason_counts["CROSS_CLASS_DUPLICATE"] += 1
            rejected_rows.append(
                {
                    "original_path": rel_display,
                    "label": label,
                    "reason": "CROSS_CLASS_DUPLICATE",
                    "detail": "Identical SHA-256 hash found in both 'real' and 'fake' raw folders.",
                    "duplicate_of": sha,
                }
            )
            continue

        if sha in seen_hashes:
            reason_counts["EXACT_DUPLICATE"] += 1
            rejected_rows.append(
                {
                    "original_path": rel_display,
                    "label": label,
                    "reason": "EXACT_DUPLICATE",
                    "detail": f"Exact SHA-256 duplicate ({sha[:12]}...).",
                    "duplicate_of": seen_hashes[sha],
                }
            )
            continue

        if dhash_threshold >= 0 and rec["dhash"]:
            near_match_path = None
            for prev_dhash, _prev_label, prev_path in accepted_dhashes:
                if hamming_distance_hex(rec["dhash"], prev_dhash) <= dhash_threshold:
                    near_match_path = prev_path
                    break
            if near_match_path is not None:
                reason_counts["NEAR_DUPLICATE"] += 1
                rejected_rows.append(
                    {
                        "original_path": rel_display,
                        "label": label,
                        "reason": "NEAR_DUPLICATE",
                        "detail": f"Perceptual dHash within distance <= {dhash_threshold}.",
                        "duplicate_of": near_match_path,
                    }
                )
                continue

        if max_per_class is not None and class_kept_counts[label] >= max_per_class:
            reason_counts["CAP_EXCLUDED"] += 1
            rejected_rows.append(
                {
                    "original_path": rel_display,
                    "label": label,
                    "reason": "CAP_EXCLUDED",
                    "detail": f"Excluded due to --max-per-class={max_per_class}.",
                    "duplicate_of": "",
                }
            )
            continue

        seen_hashes[sha] = rel_display
        if dhash_threshold >= 0 and rec["dhash"]:
            accepted_dhashes.append((rec["dhash"], label, rel_display))
        class_kept_counts[label] += 1
        accepted_records.append(rec)

    # Pass 4: Convert to RGB, resize cleanly, and save to processed/_staged/
    manifest_rows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(accepted_records, start=1):
        label = rec["label"]
        image_id = f"{label}_{rec['sha256'][:12]}_{idx:06d}"
        staged_path = paths.staged_dir / label / f"{image_id}.{out_fmt}"

        try:
            with Image.open(rec["file_path"]) as img:
                rgb = img.convert("RGB")
                resized = rgb.resize((input_size, input_size), Image.Resampling.BILINEAR)
                save_kwargs: Dict[str, Any] = {}
                if pil_save_format == "JPEG":
                    save_kwargs = {"quality": jpeg_quality, "subsampling": 0}
                resized.save(staged_path, format=pil_save_format, **save_kwargs)
        except Exception as exc:
            reason_counts["RESIZE_ERROR"] += 1
            rejected_rows.append(
                {
                    "original_path": rec["original_path"],
                    "label": label,
                    "reason": "RESIZE_ERROR",
                    "detail": str(exc),
                    "duplicate_of": "",
                }
            )
            continue

        manifest_rows.append(
            {
                "image_id": image_id,
                "label": label,
                "group_id": rec["group_id"],
                "original_path": rec["original_path"],
                "staged_path": str(staged_path.relative_to(paths.root)),
                "original_format": rec["original_format"],
                "original_mode": rec["original_mode"],
                "original_width": rec["original_width"],
                "original_height": rec["original_height"],
                "processed_width": input_size,
                "processed_height": input_size,
                "sha256": rec["sha256"],
                "dhash": rec["dhash"],
            }
        )

    # Write CSV manifests
    with paths.manifest_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    with paths.rejected_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REJECTED_FIELDS)
        writer.writeheader()
        writer.writerows(rejected_rows)

    accepted_by_class = {
        label: sum(1 for row in manifest_rows if row["label"] == label)
        for label in CLASSES
    }

    summary = {
        "input_size": [input_size, input_size],
        "output_format": out_fmt,
        "dhash_threshold": dhash_threshold,
        "group_by_subfolder": group_by_subfolder,
        "group_regex_pattern": group_regex_pattern,
        "max_per_class": max_per_class,
        "raw_file_count_total": sum(raw_counts.values()),
        "raw_file_count_by_class": raw_counts,
        "accepted_count_total": len(manifest_rows),
        "accepted_count_by_class": accepted_by_class,
        "rejected_count_total": len(rejected_rows),
        "rejected_count_by_reason": dict(sorted(reason_counts.items())),
    }

    paths.preprocessing_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write base normalization configuration (training-split stats added by analyze_dataset.py)
    norm_config = {
        "input_size": [input_size, input_size],
        "color_mode": "RGB",
        "pixel_scale": "0.0_to_1.0_before_normalization",
        "imagenet_normalization": {
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "note": "Standard default for transfer learning with pretrained PyTorch backbones.",
        },
        "training_split_normalization": None,
    }
    paths.normalization_json.write_text(json.dumps(norm_config, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate, deduplicate, and preprocess raw deepfake images.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--output-format", choices=["jpg", "png"], default=DEFAULT_OUTPUT_FORMAT)
    parser.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY)
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=-1,
        help="Optional perceptual dHash Hamming distance threshold (e.g., 4). -1 disables near-duplicate filtering.",
    )
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument(
        "--group-by-subfolder",
        action="store_true",
        help="Treat top-level subfolder names inside raw/{real,fake}/ as subject/source group IDs.",
    )
    parser.add_argument(
        "--group-regex",
        type=str,
        default=None,
        help="Regex capturing a group ID from filenames (e.g., '^(vid\\d+)_').",
    )
    args = parser.parse_args()

    summary = run_preprocessing(
        dataset_root=args.dataset_root,
        input_size=args.input_size,
        output_format=args.output_format,
        jpeg_quality=args.jpeg_quality,
        dhash_threshold=args.dhash_threshold,
        max_per_class=args.max_per_class,
        group_by_subfolder=args.group_by_subfolder,
        group_regex_pattern=args.group_regex,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
