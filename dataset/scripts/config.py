"""
config.py — Shared Configuration & Path Helpers for Stage 3 Dataset Pipeline

Centralizes defaults so preprocessing, splitting, analysis, and the future
Stage 4 PyTorch training script stay consistent with Stage 2's backend
(`backend/services/prediction_service.py` defaults to 224x224 RGB input).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

# Default directory locations (can be overridden via CLI --dataset-root)
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parent.parent

CLASSES: Tuple[str, str] = ("real", "fake")
SPLITS: Tuple[str, str, str] = ("train", "validation", "test")

# Allowed image formats for raw dataset ingestion
ALLOWED_RAW_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}

# Default preprocessing settings (aligned with Stage 2 PredictionService)
DEFAULT_INPUT_SIZE = 224
DEFAULT_OUTPUT_FORMAT = "jpg"
DEFAULT_JPEG_QUALITY = 95

# Standard reproducible 70 / 15 / 15 split settings
DEFAULT_SEED = 42
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15

# Standard ImageNet normalization (recommended for pretrained PyTorch CNNs)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class DatasetPaths:
    """Resolved folder and report paths rooted at `root`."""

    root: Path

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "processed"

    @property
    def staged_dir(self) -> Path:
        return self.processed_dir / "_staged"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def manifest_csv(self) -> Path:
        return self.reports_dir / "preprocessed_manifest.csv"

    @property
    def rejected_csv(self) -> Path:
        return self.reports_dir / "rejected_files.csv"

    @property
    def preprocessing_summary_json(self) -> Path:
        return self.reports_dir / "preprocessing_summary.json"

    @property
    def split_manifest_csv(self) -> Path:
        return self.reports_dir / "split_manifest.csv"

    @property
    def normalization_json(self) -> Path:
        return self.reports_dir / "normalization_config.json"

    @property
    def analysis_report_json(self) -> Path:
        return self.reports_dir / "dataset_analysis_report.json"

    @property
    def analysis_report_md(self) -> Path:
        return self.reports_dir / "dataset_analysis_report.md"

    @property
    def distribution_chart_png(self) -> Path:
        return self.reports_dir / "class_distribution.png"

    def ensure_structure(self) -> None:
        """Create required raw, processed, and report folders if missing."""
        for label in CLASSES:
            (self.raw_dir / label).mkdir(parents=True, exist_ok=True)
            (self.staged_dir / label).mkdir(parents=True, exist_ok=True)
            for split_name in SPLITS:
                (self.processed_dir / split_name / label).mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
