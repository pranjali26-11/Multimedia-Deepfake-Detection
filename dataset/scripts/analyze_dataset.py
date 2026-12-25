"""
analyze_dataset.py — Dataset Statistics Report, Training-Only Normalization & Chart Generator

Outputs inside `dataset/reports/`:
- `dataset_analysis_report.json` — machine-readable counts, dimensions & split distribution.
- `dataset_analysis_report.md`   — human-readable summary with honesty/limitations disclaimer.
- `class_distribution.png`       — two-panel Matplotlib chart (overall & per-split class counts).
- Updates `normalization_config.json` with RGB channel mean/std computed STRICTLY
  from the **training split only** (never validation or test data!).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")  # Headless rendering for Windows terminals & Google Colab
import matplotlib.pyplot as plt  # noqa: E402

from dataset.scripts.config import (
    CLASSES,
    DEFAULT_DATASET_ROOT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SPLITS,
    DatasetPaths,
)


def _compute_train_channel_stats(paths: DatasetPaths, split_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    """Compute exact per-channel RGB mean and std on [0, 1] using ONLY training images."""
    train_rows = [r for r in split_rows if r["split"] == "train"]
    if not train_rows:
        return {"mean": None, "std": None, "images_used": 0}

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for row in train_rows:
        img_path = paths.root / row["processed_path"]
        with Image.open(img_path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
        pixels = arr.shape[0] * arr.shape[1]
        total_pixels += pixels
        channel_sum += arr.sum(axis=(0, 1))
        channel_sq_sum += np.square(arr).sum(axis=(0, 1))

    mean = channel_sum / total_pixels
    variance = np.maximum((channel_sq_sum / total_pixels) - np.square(mean), 0.0)
    std = np.sqrt(variance)

    return {
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
        "images_used": len(train_rows),
        "note": "Computed strictly from the training split only to avoid data leakage.",
    }


def _dimension_stats(values: List[int]) -> Dict[str, Any]:
    if not values:
        return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    arr = np.array(values, dtype=np.float64)
    return {
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
    }


def _generate_distribution_chart(
    accepted_by_class: Dict[str, int],
    split_distribution: Dict[str, Dict[str, int]],
    output_path: Path,
) -> None:
    """Create a clean two-panel PNG chart showing class balance overall and per split."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    color_real = "#2563EB"  # Blue
    color_fake = "#E11D48"  # Rose

    # Panel 1: Overall Real vs Fake
    labels = ["Real", "Fake"]
    totals = [accepted_by_class.get("real", 0), accepted_by_class.get("fake", 0)]
    bars = axes[0].bar(labels, totals, color=[color_real, color_fake], width=0.52, edgecolor="#E2E8F0")
    axes[0].set_title("Overall Accepted Class Distribution", fontsize=11.5, fontweight="bold", pad=12)
    axes[0].set_ylabel("Number of Images")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_axisbelow(True)
    for bar, value in zip(bars, totals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + max(totals, default=1) * 0.02,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Panel 2: Train / Validation / Test split breakdown
    split_labels = ["Train (70%)", "Validation (15%)", "Test (15%)"]
    x = np.arange(len(SPLITS))
    bar_width = 0.34
    real_counts = [split_distribution[s].get("real", 0) for s in SPLITS]
    fake_counts = [split_distribution[s].get("fake", 0) for s in SPLITS]

    b1 = axes[1].bar(x - bar_width / 2, real_counts, bar_width, label="Real", color=color_real)
    b2 = axes[1].bar(x + bar_width / 2, fake_counts, bar_width, label="Fake", color=color_fake)
    axes[1].set_title("Train / Validation / Test Split Distribution", fontsize=11.5, fontweight="bold", pad=12)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(split_labels)
    axes[1].set_ylabel("Number of Images")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].set_axisbelow(True)

    max_val = max(real_counts + fake_counts, default=1)
    for bars_group in (b1, b2):
        for bar in bars_group:
            val = int(bar.get_height())
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                val + max_val * 0.02,
                f"{val:,}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(y=0.14)

    fig.suptitle(
        "Multimedia Deepfake Detection System — Dataset Class Distribution",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_analysis(dataset_root: Path = DEFAULT_DATASET_ROOT) -> Dict[str, Any]:
    """Generate JSON/Markdown dataset reports, normalization stats, and PNG chart."""
    paths = DatasetPaths(Path(dataset_root))
    if not paths.manifest_csv.is_file() or not paths.split_manifest_csv.is_file():
        raise FileNotFoundError(
            "Required manifest CSV files are missing. Run preprocess.py and split_dataset.py first."
        )

    with paths.manifest_csv.open("r", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))

    with paths.split_manifest_csv.open("r", encoding="utf-8") as handle:
        split_rows = list(csv.DictReader(handle))

    rejected_rows: List[Dict[str, str]] = []
    if paths.rejected_csv.is_file():
        with paths.rejected_csv.open("r", encoding="utf-8") as handle:
            rejected_rows = list(csv.DictReader(handle))

    preprocessing_summary: Dict[str, Any] = {}
    if paths.preprocessing_summary_json.is_file():
        preprocessing_summary = json.loads(paths.preprocessing_summary_json.read_text(encoding="utf-8"))

    # Counts
    accepted_by_class = {
        label: sum(1 for r in manifest_rows if r["label"] == label)
        for label in CLASSES
    }
    rejected_by_reason = Counter(r["reason"] for r in rejected_rows)

    corrupted_count = rejected_by_reason.get("CORRUPTED_IMAGE", 0)
    duplicate_count = (
        rejected_by_reason.get("EXACT_DUPLICATE", 0)
        + rejected_by_reason.get("CROSS_CLASS_DUPLICATE", 0)
        + rejected_by_reason.get("NEAR_DUPLICATE", 0)
    )

    widths = [int(r["original_width"]) for r in manifest_rows]
    heights = [int(r["original_height"]) for r in manifest_rows]
    format_counts = Counter(r["original_format"] for r in manifest_rows)
    mode_counts = Counter(r["original_mode"] for r in manifest_rows)

    split_distribution: Dict[str, Dict[str, int]] = {
        s: {label: 0 for label in CLASSES} for s in SPLITS
    }
    for row in split_rows:
        split_distribution[row["split"]][row["label"]] += 1

    # Compute training-split-only normalization stats (zero test/validation leakage)
    train_norm_stats = _compute_train_channel_stats(paths, split_rows)
    norm_config: Dict[str, Any] = {
        "input_size": preprocessing_summary.get("input_size", [224, 224]),
        "color_mode": "RGB",
        "imagenet_normalization": {
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "note": "Standard default for transfer learning with pretrained PyTorch backbones.",
        },
        "training_split_normalization": train_norm_stats,
    }
    paths.normalization_json.write_text(json.dumps(norm_config, indent=2), encoding="utf-8")

    # Generate class distribution chart
    _generate_distribution_chart(
        accepted_by_class=accepted_by_class,
        split_distribution=split_distribution,
        output_path=paths.distribution_chart_png,
    )

    report: Dict[str, Any] = {
        "total_raw_files_scanned": preprocessing_summary.get(
            "raw_file_count_total", len(manifest_rows) + len(rejected_rows)
        ),
        "total_accepted_images": len(manifest_rows),
        "real_image_count": accepted_by_class["real"],
        "fake_image_count": accepted_by_class["fake"],
        "corrupted_image_count": corrupted_count,
        "duplicate_image_count": duplicate_count,
        "total_rejected_files": len(rejected_rows),
        "rejected_by_reason": dict(sorted(rejected_by_reason.items())),
        "original_dimensions": {
            "width_px": _dimension_stats(widths),
            "height_px": _dimension_stats(heights),
        },
        "processed_size": preprocessing_summary.get("input_size", [224, 224]),
        "original_formats": dict(sorted(format_counts.items())),
        "original_color_modes": dict(sorted(mode_counts.items())),
        "split_distribution": split_distribution,
        "totals_by_split": {s: sum(split_distribution[s].values()) for s in SPLITS},
        "normalization_config_path": str(paths.normalization_json.name),
        "distribution_chart_path": str(paths.distribution_chart_png.name),
        "disclaimer": (
            "Benchmark dataset statistics and future validation accuracy do not guarantee "
            "real-world deepfake detection reliability against unseen generators, heavy "
            "compression, or out-of-domain media."
        ),
    }

    paths.analysis_report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Human-readable Markdown report
    w = report["original_dimensions"]["width_px"]
    h = report["original_dimensions"]["height_px"]
    md_lines = [
        "# Dataset Analysis Report",
        "",
        "## Overview",
        "",
        f"- **Total raw files scanned:** {report['total_raw_files_scanned']:,}",
        f"- **Total accepted images:** {report['total_accepted_images']:,}",
        f"- **Real images:** {report['real_image_count']:,}",
        f"- **Fake images:** {report['fake_image_count']:,}",
        f"- **Total rejected files:** {report['total_rejected_files']:,} *(logged in `rejected_files.csv`)*",
        f"- **Corrupted images detected:** {report['corrupted_image_count']:,}",
        f"- **Duplicate images detected (exact + cross-class + near):** {report['duplicate_image_count']:,}",
        "",
        "## Original Image Dimensions",
        "",
        "| Metric | Width (px) | Height (px) |",
        "| --- | ---: | ---: |",
        f"| Min | {w['min']} | {h['min']} |",
        f"| Max | {w['max']} | {h['max']} |",
        f"| Mean | {w['mean']} | {h['mean']} |",
        f"| Median | {w['median']} | {h['median']} |",
        "",
        f"- **Processed size (RGB):** `{report['processed_size'][0]} × {report['processed_size'][1]}` px",
        f"- **Original formats:** `{report['original_formats']}`",
        f"- **Original color modes:** `{report['original_color_modes']}`",
        "",
        "## Train / Validation / Test Distribution",
        "",
        "| Split | Real | Fake | Total |",
        "| --- | ---: | ---: | ---: |",
        f"| Train | {split_distribution['train']['real']:,} | {split_distribution['train']['fake']:,} | {report['totals_by_split']['train']:,} |",
        f"| Validation | {split_distribution['validation']['real']:,} | {split_distribution['validation']['fake']:,} | {report['totals_by_split']['validation']:,} |",
        f"| Test | {split_distribution['test']['real']:,} | {split_distribution['test']['fake']:,} | {report['totals_by_split']['test']:,} |",
        "",
        "## Rejected Files Breakdown",
        "",
        f"`{report['rejected_by_reason']}`",
        "",
        "## Normalization Configuration (Training Split Only)",
        "",
        f"- **Training RGB mean:** `{train_norm_stats['mean']}`",
        f"- **Training RGB std:** `{train_norm_stats['std']}`",
        f"- **ImageNet default mean:** `{IMAGENET_MEAN}`",
        f"- **ImageNet default std:** `{IMAGENET_STD}`",
        "",
        "## Class Distribution Chart",
        "",
        "![Class Distribution](class_distribution.png)",
        "",
        "---",
        "",
        f"> **Disclaimer:** {report['disclaimer']}",
    ]
    paths.analysis_report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dataset analysis report and class distribution chart.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    args = parser.parse_args()

    report = run_analysis(dataset_root=args.dataset_root)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
