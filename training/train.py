"""
train.py — Reproducible PyTorch ResNet18 Training & Validation Script (Stage 4)

IMPORTANT:
- Uses ONLY `train` and `validation` splits. The untouched `test` split is NEVER
  read during training, early stopping, or checkpoint selection.
- Designed for Google Colab GPU (with automatic CUDA mixed precision) and also
  compatible with CPU environments.
- Saves the best validation-loss checkpoint as `deepfake_model.pth` alongside
  `model_metadata.json`, `training_history.json`, and `training_curves.png`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from training.config import (  # noqa: E402
    ARCHITECTURE,
    CLASS_TO_IDX,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATASET_DIR,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NORM_CONFIG_PATH,
    DEFAULT_NUM_WORKERS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
    DEFAULT_WEIGHT_DECAY,
    DISCLAIMER,
    IDX_TO_API_CLASS,
    IDX_TO_FOLDER,
    MODEL_NAME,
    MODEL_VERSION,
    NUM_CLASSES,
    NormalizationSpec,
    get_device,
    load_normalization_config,
    set_reproducible_seed,
)
from training.data_loader import create_dataloaders  # noqa: E402
from training.model import build_resnet18_classifier, count_parameters  # noqa: E402


def _compute_class_weights(train_counts: Dict[str, int], device: torch.device) -> torch.Tensor:
    """Inverse-frequency weights computed strictly from the training split only."""
    counts = [train_counts["real"], train_counts["fake"]]
    total = sum(counts)
    weights = [total / (2.0 * max(c, 1)) for c in counts]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[float, float]:
    """Run one training or validation epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    use_amp = is_train and device.type == "cuda" and scaler is not None
    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast(device_type="cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                if is_train:
                    loss.backward()
                    optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def _plot_training_curves(
    history: List[Dict[str, Any]],
    best_epoch: int,
    output_path: Path,
) -> None:
    """Save Loss and Accuracy training/validation curves with best epoch marker."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_accuracy"] * 100.0 for h in history]
    val_acc = [h["val_accuracy"] * 100.0 for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    # Loss panel
    axes[0].plot(epochs, train_loss, label="Train Loss", color="#2563EB", linewidth=2.0, marker="o", markersize=4)
    axes[0].plot(epochs, val_loss, label="Validation Loss", color="#E11D48", linewidth=2.0, marker="s", markersize=4)
    axes[0].axvline(best_epoch, color="#059669", linestyle="--", linewidth=1.3, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("Loss per Epoch", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False)

    # Accuracy panel
    axes[1].plot(epochs, train_acc, label="Train Accuracy", color="#2563EB", linewidth=2.0, marker="o", markersize=4)
    axes[1].plot(epochs, val_acc, label="Validation Accuracy", color="#E11D48", linewidth=2.0, marker="s", markersize=4)
    axes[1].axvline(best_epoch, color="#059669", linestyle="--", linewidth=1.3, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("Accuracy per Epoch", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 102)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("ResNet18 Transfer Learning — Training & Validation Curves", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _save_checkpoint_and_metadata(
    model: nn.Module,
    norm_spec: NormalizationSpec,
    output_dir: Path,
    dropout: float,
    best_epoch: int,
    best_val_loss: float,
    best_val_acc: float,
    seed: int,
    train_counts: Dict[str, int],
    val_counts: Dict[str, int],
) -> Tuple[Path, Path]:
    """Save `deepfake_model.pth` checkpoint and matching `model_metadata.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "deepfake_model.pth"
    meta_path = output_dir / "model_metadata.json"

    metadata: Dict[str, Any] = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "architecture": ARCHITECTURE,
        "num_classes": NUM_CLASSES,
        "class_to_idx": dict(CLASS_TO_IDX),
        "idx_to_folder": {str(k): v for k, v in IDX_TO_FOLDER.items()},
        "idx_to_class": {str(k): v for k, v in IDX_TO_API_CLASS.items()},
        "input_size": list(norm_spec.input_size),
        "color_mode": norm_spec.color_mode,
        "normalization": {
            "source": norm_spec.source,
            "mean": norm_spec.mean,
            "std": norm_spec.std,
        },
        "dropout": dropout,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_accuracy": round(best_val_acc, 6),
        "seed": seed,
        "split_counts_used_for_training": {
            "train": train_counts,
            "validation": val_counts,
        },
        "disclaimer": DISCLAIMER,
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        **metadata,
    }

    torch.save(checkpoint, ckpt_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return ckpt_path, meta_path


def run_training(
    processed_dir: Path = DEFAULT_DATASET_DIR,
    norm_config_path: Path = DEFAULT_NORM_CONFIG_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    norm_source: str = "imagenet",
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    dropout: float = DEFAULT_DROPOUT,
    patience: int = DEFAULT_PATIENCE,
    seed: int = DEFAULT_SEED,
    num_workers: int = DEFAULT_NUM_WORKERS,
    freeze_backbone: bool = False,
    use_class_weights: bool = False,
    pretrained: bool = True,
) -> Dict[str, Any]:
    """Train ResNet18 binary classifier using train & validation splits only."""
    set_reproducible_seed(seed)
    device = get_device()
    norm_spec = load_normalization_config(norm_config_path, source=norm_source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    loaders, datasets = create_dataloaders(
        processed_dir=processed_dir,
        norm_spec=norm_spec,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    train_counts = datasets["train"].class_counts
    val_counts = datasets["validation"].class_counts
    print(f"Device: {device}")
    print(f"Normalization ({norm_spec.source}): mean={norm_spec.mean}, std={norm_spec.std}")
    print(f"Class mapping: {CLASS_TO_IDX} -> API: {IDX_TO_API_CLASS}")
    print(f"Train counts: {train_counts} | Validation counts: {val_counts}")
    print("Note: The untouched test split is NOT accessed during training.")

    model = build_resnet18_classifier(
        num_classes=NUM_CLASSES,
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
    ).to(device)
    param_info = count_parameters(model)
    print(f"Model parameters — total: {param_info['total']:,} | trainable: {param_info['trainable']:,}")

    weight_tensor = _compute_class_weights(train_counts, device) if use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    min_delta = 1e-4

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        train_loss, train_acc = _run_epoch(
            model, loaders["train"], criterion, device, optimizer=optimizer, scaler=scaler
        )
        val_loss, val_acc = _run_epoch(
            model, loaders["validation"], criterion, device, optimizer=None
        )
        scheduler.step(val_loss)
        elapsed = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_acc, 6),
            "learning_rate": current_lr,
            "duration_sec": round(elapsed, 2),
        }
        history.append(record)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc * 100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc * 100:.2f}% | "
            f"lr={current_lr:.2e} | {elapsed:.1f}s"
        )

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_checkpoint_and_metadata(
                model=model,
                norm_spec=norm_spec,
                output_dir=output_dir,
                dropout=dropout,
                best_epoch=best_epoch,
                best_val_loss=best_val_loss,
                best_val_acc=best_val_acc,
                seed=seed,
                train_counts=train_counts,
                val_counts=val_counts,
            )
            print(f"  -> Saved new best checkpoint (val_loss={best_val_loss:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                break

    history_payload = {
        "architecture": ARCHITECTURE,
        "device": str(device),
        "seed": seed,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_accuracy": round(best_val_acc, 6),
        "hyperparameters": {
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "dropout": dropout,
            "patience": patience,
            "freeze_backbone": freeze_backbone,
            "use_class_weights": use_class_weights,
            "norm_source": norm_source,
            "pretrained": pretrained,
        },
        "history": history,
    }

    (output_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    _plot_training_curves(history, best_epoch, output_dir / "training_curves.png")

    print(
        f"\nTraining complete! Best checkpoint: epoch {best_epoch} "
        f"(val_loss={best_val_loss:.4f}, val_acc={best_val_acc * 100:.2f}%)."
    )
    print(f"Saved artefacts to: {output_dir}")
    return history_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pretrained ResNet18 binary deepfake classifier.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--norm-config", type=Path, default=DEFAULT_NORM_CONFIG_PATH)
    parser.add_argument("--norm-source", choices=["imagenet", "train"], default="imagenet")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    run_training(
        processed_dir=args.processed_dir,
        norm_config_path=args.norm_config,
        output_dir=args.output_dir,
        norm_source=args.norm_source,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        patience=args.patience,
        seed=args.seed,
        num_workers=args.num_workers,
        freeze_backbone=args.freeze_backbone,
        use_class_weights=args.use_class_weights,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
