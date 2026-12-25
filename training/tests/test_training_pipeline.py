"""
test_training_pipeline.py — Fast Structural & Integrity Tests (Stage 4)

Verifies:
- Locked binary class mapping (real=0/genuine, fake=1/potentially_manipulated).
- Normalization config loads real Stage 3 values cleanly for both 'imagenet' and 'train'.
- Augmentation transforms exist ONLY on 'train'; validation/test are deterministic.
- Actual processed splits exist and match expected non-empty structure.
- ResNet18 model outputs shape (B, 2), supports freeze_backbone, and checkpoint
  save/reload round-trips metadata accurately.

Note: Does NOT run full training or claim any accuracy metrics!
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.config import (  # noqa: E402
    CLASS_TO_IDX,
    DEFAULT_DATASET_DIR,
    DEFAULT_NORM_CONFIG_PATH,
    IDX_TO_API_CLASS,
    load_normalization_config,
)
from training.data_loader import (  # noqa: E402
    BinaryDeepfakeDataset,
    build_transforms,
    verify_processed_splits,
)
from training.evaluate import load_checkpoint  # noqa: E402
from training.model import build_resnet18_classifier, count_parameters  # noqa: E402
from training.train import _save_checkpoint_and_metadata  # noqa: E402


class TrainingPipelineStructureTest(unittest.TestCase):
    def test_locked_class_mapping_matches_backend(self) -> None:
        self.assertEqual(CLASS_TO_IDX, {"real": 0, "fake": 1})
        self.assertEqual(IDX_TO_API_CLASS, {0: "genuine", 1: "potentially_manipulated"})

    def test_normalization_config_loads_imagenet_and_train(self) -> None:
        imgnet = load_normalization_config(DEFAULT_NORM_CONFIG_PATH, source="imagenet")
        self.assertEqual(imgnet.input_size, (224, 224))
        self.assertEqual(imgnet.mean, [0.485, 0.456, 0.406])
        self.assertEqual(imgnet.std, [0.229, 0.224, 0.225])

        train_norm = load_normalization_config(DEFAULT_NORM_CONFIG_PATH, source="train")
        self.assertEqual(train_norm.input_size, (224, 224))
        self.assertEqual(len(train_norm.mean), 3)
        self.assertEqual(len(train_norm.std), 3)

    def test_augmentation_only_on_training_split(self) -> None:
        norm = load_normalization_config(DEFAULT_NORM_CONFIG_PATH, source="imagenet")
        tfms = build_transforms(norm)

        train_types = tuple(type(t) for t in tfms["train"].transforms)
        val_types = tuple(type(t) for t in tfms["validation"].transforms)
        test_types = tuple(type(t) for t in tfms["test"].transforms)

        self.assertIn(transforms.RandomHorizontalFlip, train_types)
        self.assertIn(transforms.RandomRotation, train_types)
        self.assertIn(transforms.ColorJitter, train_types)

        for eval_types in (val_types, test_types):
            self.assertNotIn(transforms.RandomHorizontalFlip, eval_types)
            self.assertNotIn(transforms.RandomRotation, eval_types)
            self.assertNotIn(transforms.ColorJitter, eval_types)

    def test_actual_processed_dataset_splits_present(self) -> None:
        counts = verify_processed_splits(DEFAULT_DATASET_DIR)
        for split_name in ("train", "validation", "test"):
            self.assertGreater(counts[split_name]["real"], 0)
            self.assertGreater(counts[split_name]["fake"], 0)

        norm = load_normalization_config(DEFAULT_NORM_CONFIG_PATH, source="imagenet")
        ds = BinaryDeepfakeDataset(
            split_dir=DEFAULT_DATASET_DIR / "validation",
            transform=build_transforms(norm)["validation"],
        )
        tensor, label = ds[0]
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertIn(label, (0, 1))

    def test_resnet18_forward_freeze_and_checkpoint_roundtrip(self) -> None:
        model = build_resnet18_classifier(pretrained=False, dropout=0.3, freeze_backbone=True)
        params = count_parameters(model)
        self.assertLess(params["trainable"], params["total"])

        x = torch.randn(2, 3, 224, 224)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 2))

        norm = load_normalization_config(DEFAULT_NORM_CONFIG_PATH, source="imagenet")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path, meta_path = _save_checkpoint_and_metadata(
                model=model,
                norm_spec=norm,
                output_dir=Path(tmp),
                dropout=0.3,
                best_epoch=1,
                best_val_loss=0.5,
                best_val_acc=0.75,
                seed=42,
                train_counts={"real": 10, "fake": 10},
                val_counts={"real": 2, "fake": 2},
            )
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue(meta_path.is_file())

            reloaded, meta = load_checkpoint(ckpt_path, device=torch.device("cpu"))
            self.assertEqual(meta["architecture"], "resnet18")
            self.assertEqual(meta["class_to_idx"], {"real": 0, "fake": 1})
            self.assertEqual(meta["idx_to_class"], {"0": "genuine", "1": "potentially_manipulated"})
            self.assertEqual(meta["input_size"], [224, 224])
            with torch.no_grad():
                out = reloaded(x)
            self.assertEqual(tuple(out.shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
