"""
data_loader.py — Deterministic PyTorch Datasets & DataLoaders (Stage 4)

Guarantees:
- Explicit class mapping: `real -> 0 (genuine)`, `fake -> 1 (potentially_manipulated)`.
- Training-only data augmentation (horizontal flip, gentle rotation, mild color jitter).
- Zero random augmentation on validation or test datasets.
- Respects existing Stage 3 `processed/{train,validation,test}/{real,fake}/` splits.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from training.config import (
    CLASS_TO_IDX,
    DEFAULT_SEED,
    NormalizationSpec,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_transforms(norm_spec: NormalizationSpec) -> Dict[str, transforms.Compose]:
    """
    Build separate transforms for training vs. validation/test.
    Random augmentation is applied strictly to training data only.
    """
    size = norm_spec.input_size

    train_transform = transforms.Compose(
        [
            transforms.Resize(size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
                hue=0.02,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_spec.mean, std=norm_spec.std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_spec.mean, std=norm_spec.std),
        ]
    )

    return {
        "train": train_transform,
        "validation": eval_transform,
        "test": eval_transform,
    }


class BinaryDeepfakeDataset(Dataset):
    """
    Folder-based binary image dataset with locked `CLASS_TO_IDX` mapping.
    Prevents PyTorch ImageFolder's alphabetical ordering from inverting labels.
    """

    def __init__(
        self,
        split_dir: Path,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.transform = transform
        self.class_to_idx = dict(CLASS_TO_IDX)
        self.samples: List[Tuple[Path, int]] = []
        self.class_counts: Dict[str, int] = {label: 0 for label in CLASS_TO_IDX}

        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        for label, class_idx in self.class_to_idx.items():
            class_dir = self.split_dir / label
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class folder: {class_dir}")

            files = sorted(
                p
                for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            self.class_counts[label] = len(files)
            for img_path in files:
                self.samples.append((img_path, class_idx))

        if not self.samples:
            raise ValueError(f"No supported image files found in {self.split_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            tensor = transforms.ToTensor()(rgb)
        return tensor, label


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def verify_processed_splits(processed_dir: Path) -> Dict[str, Dict[str, int]]:
    """Verify all 6 split/class folders exist and contain images before training."""
    processed_dir = Path(processed_dir)
    counts: Dict[str, Dict[str, int]] = {}
    for split_name in ("train", "validation", "test"):
        counts[split_name] = {}
        for label in ("real", "fake"):
            folder = processed_dir / split_name / label
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing required folder: {folder}")
            file_count = sum(
                1
                for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            if file_count == 0:
                raise ValueError(f"Split folder is empty: {folder}")
            counts[split_name][label] = file_count
    return counts


def create_dataloaders(
    processed_dir: Path,
    norm_spec: NormalizationSpec,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    pin_memory: bool = True,
) -> Tuple[Dict[str, DataLoader], Dict[str, BinaryDeepfakeDataset]]:
    """Create train, validation, and untouched test DataLoaders."""
    processed_dir = Path(processed_dir)
    verify_processed_splits(processed_dir)
    tfm_map = build_transforms(norm_spec)

    datasets: Dict[str, BinaryDeepfakeDataset] = {
        split_name: BinaryDeepfakeDataset(
            split_dir=processed_dir / split_name,
            transform=tfm_map[split_name],
        )
        for split_name in ("train", "validation", "test")
    }

    generator = torch.Generator()
    generator.manual_seed(seed)

    effective_pin_memory = pin_memory and torch.cuda.is_available()

    loaders: Dict[str, DataLoader] = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=effective_pin_memory,
            worker_init_fn=_seed_worker,
            generator=generator,
        ),
        "validation": DataLoader(
            datasets["validation"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=effective_pin_memory,
            worker_init_fn=_seed_worker,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=effective_pin_memory,
            worker_init_fn=_seed_worker,
        ),
    }

    return loaders, datasets
