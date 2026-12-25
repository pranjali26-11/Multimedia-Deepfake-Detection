"""
config.py — Shared Configuration, Reproducibility & Normalization Loader (Stage 4)

Explicitly locks class mapping to match Stage 2's backend contract:
  folder "real" -> index 0 -> API class "genuine"
  folder "fake" -> index 1 -> API class "potentially_manipulated"

(Unlike PyTorch ImageFolder's alphabetical default which would map fake=0, real=1!)
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset" / "processed"
DEFAULT_NORM_CONFIG_PATH = PROJECT_ROOT / "dataset" / "reports" / "normalization_config.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "training" / "outputs"

# Locked binary class mapping aligned with backend/services/prediction_service.py
CLASS_TO_IDX: Dict[str, int] = {"real": 0, "fake": 1}
IDX_TO_FOLDER: Dict[int, str] = {0: "real", 1: "fake"}
IDX_TO_API_CLASS: Dict[int, str] = {0: "genuine", 1: "potentially_manipulated"}
CLASS_NAMES: Tuple[str, str] = ("real", "fake")
NUM_CLASSES = 2

# Architecture & API metadata
ARCHITECTURE = "resnet18"
MODEL_NAME = "ImageDeepfakeClassifier"
MODEL_VERSION = "1.0"
DEFAULT_INPUT_SIZE = (224, 224)
DEFAULT_DROPOUT = 0.3

# Default ImageNet normalization fallback (also read from normalization_config.json)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Default training hyperparameters
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_PATIENCE = 5
DEFAULT_NUM_WORKERS = 2

DISCLAIMER = (
    "Evaluation metrics reflect performance on this specific benchmark test split only "
    "and do not guarantee real-world deepfake detection reliability against unseen "
    "generators, heavy compression, or out-of-domain media."
)


@dataclass(frozen=True)
class NormalizationSpec:
    """Normalization parameters loaded from Stage 3 `normalization_config.json`."""

    source: str
    mean: List[float]
    std: List[float]
    input_size: Tuple[int, int]
    color_mode: str


def load_normalization_config(
    config_path: Path = DEFAULT_NORM_CONFIG_PATH,
    source: str = "imagenet",
) -> NormalizationSpec:
    """
    Load preprocessing/normalization settings written in Stage 3.

    Args:
        config_path: Path to `dataset/reports/normalization_config.json`.
        source: `"imagenet"` (recommended default for pretrained ResNet18) or
            `"train"` (strictly training-split RGB mean/std computed in Stage 3).
    """
    if source not in {"imagenet", "train"}:
        raise ValueError("Normalization source must be 'imagenet' or 'train'.")

    if not config_path.is_file():
        if source == "train":
            raise FileNotFoundError(
                f"Cannot use 'train' normalization: {config_path} not found."
            )
        return NormalizationSpec(
            source="imagenet",
            mean=list(IMAGENET_MEAN),
            std=list(IMAGENET_STD),
            input_size=DEFAULT_INPUT_SIZE,
            color_mode="RGB",
        )

    raw: Dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    size_list = raw.get("input_size", list(DEFAULT_INPUT_SIZE))
    input_size = (int(size_list[0]), int(size_list[1]))
    color_mode = str(raw.get("color_mode", "RGB"))

    if source == "train":
        train_stats = raw.get("training_split_normalization")
        if not train_stats or not train_stats.get("mean") or not train_stats.get("std"):
            raise ValueError(
                f"'training_split_normalization' is missing in {config_path}. Run analyze_dataset.py first."
            )
        mean = [float(x) for x in train_stats["mean"]]
        std = [float(x) for x in train_stats["std"]]
    else:
        imgnet = raw.get("imagenet_normalization", {})
        mean = [float(x) for x in imgnet.get("mean", IMAGENET_MEAN)]
        std = [float(x) for x in imgnet.get("std", IMAGENET_STD)]

    return NormalizationSpec(
        source=source,
        mean=mean,
        std=std,
        input_size=input_size,
        color_mode=color_mode,
    )


def set_reproducible_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select CUDA GPU when available (Google Colab), else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
