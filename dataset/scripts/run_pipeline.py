"""
run_pipeline.py — End-to-End Orchestrator for Stage 3 Dataset Preparation

Runs:
  1. preprocess.py     (validate, deduplicate, RGB convert, resize -> _staged/)
  2. split_dataset.py  (reproducible 70/15/15 stratified leakage-free split)
  3. analyze_dataset.py (training-only normalization, JSON/MD report, PNG chart)

Usage:
  python -m dataset.scripts.run_pipeline --input-size 224 --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset.scripts.analyze_dataset import run_analysis
from dataset.scripts.config import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_INPUT_SIZE,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_OUTPUT_FORMAT,
    DEFAULT_SEED,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
)
from dataset.scripts.preprocess import run_preprocessing
from dataset.scripts.split_dataset import run_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Stage 3 dataset preprocessing pipeline.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--output-format", choices=["jpg", "png"], default=DEFAULT_OUTPUT_FORMAT)
    parser.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY)
    parser.add_argument("--dhash-threshold", type=int, default=-1)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--group-by-subfolder", action="store_true")
    parser.add_argument("--group-regex", type=str, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    args = parser.parse_args()

    print("[1/3] Validating, deduplicating, and preprocessing raw images...")
    prep_summary = run_preprocessing(
        dataset_root=args.dataset_root,
        input_size=args.input_size,
        output_format=args.output_format,
        jpeg_quality=args.jpeg_quality,
        dhash_threshold=args.dhash_threshold,
        max_per_class=args.max_per_class,
        group_by_subfolder=args.group_by_subfolder,
        group_regex_pattern=args.group_regex,
    )
    print(f"      Accepted: {prep_summary['accepted_count_total']} | Rejected: {prep_summary['rejected_count_total']}")

    if prep_summary["accepted_count_total"] == 0:
        print("No valid images found in dataset/raw/real or dataset/raw/fake.")
        print("Follow dataset/COLAB_AND_SETUP_GUIDE.md to download and place raw images first.")
        return

    print("[2/3] Splitting dataset (stratified, reproducible, leakage-checked)...")
    split_summary = run_split(
        dataset_root=args.dataset_root,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(f"      Splits: {split_summary['totals_by_split']} | Leakage check passed: {split_summary['leakage_check_passed']}")

    print("[3/3] Generating dataset analysis report, normalization config, and chart...")
    report = run_analysis(dataset_root=args.dataset_root)
    print("\nStage 3 complete! Summary:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
