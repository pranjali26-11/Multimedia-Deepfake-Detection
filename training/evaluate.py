"""
evaluate.py — Untouched Test Split Evaluation & Report Generator (Stage 4)

Evaluates a saved `deepfake_model.pth` checkpoint strictly on the untouched
`dataset/processed/test/{real,fake}/` split and generates:
- `evaluation_report.json`
- `evaluation_report.md`
- `confusion_matrix.png`
- `roc_curve.png`

Reconstructs input size, dropout, and normalization directly from the checkpoint
metadata so evaluation preprocessing always matches training preprocessing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from training.config import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATASET_DIR,
    DEFAULT_NUM_WORKERS,
    DEFAULT_OUTPUT_DIR,
    DISCLAIMER,
    get_device,
)
from training.data_loader import BinaryDeepfakeDataset  # noqa: E402
from training.model import build_resnet18_classifier  # noqa: E402


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load model weights and metadata dictionary from `deepfake_model.pth`."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    num_classes = int(checkpoint.get("num_classes", 2))
    dropout = float(checkpoint.get("dropout", 0.3))

    model = build_resnet18_classifier(
        num_classes=num_classes,
        pretrained=False,
        dropout=dropout,
        freeze_backbone=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def _plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Save a crisp annotated 2x2 confusion matrix PNG."""
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Real (0)", "Fake (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted Label",
        ylabel="True Label",
        title="Test Split Confusion Matrix",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                f"{val:,}",
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if val > thresh else "#0F172A",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curve(
    y_true: np.ndarray,
    y_prob_fake: np.ndarray,
    auc_score: float,
    output_path: Path,
) -> None:
    """Save ROC curve PNG for binary class 'Fake / Potentially Manipulated'."""
    from sklearn.metrics import roc_curve  # noqa: PLC0415

    fpr, tpr, _ = roc_curve(y_true, y_prob_fake)

    fig, ax = plt.subplots(figsize=(5.8, 4.8), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    ax.plot(fpr, tpr, color="#2563EB", linewidth=2.2, label=f"ResNet18 (ROC-AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.4, label="Random Baseline (0.5000)")
    ax.set(
        xlim=[0.0, 1.0],
        ylim=[0.0, 1.02],
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="Test Split ROC Curve (Positive Class: Fake)",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    checkpoint_path: Path = DEFAULT_OUTPUT_DIR / "deepfake_model.pth",
    processed_dir: Path = DEFAULT_DATASET_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
) -> Dict[str, Any]:
    """Evaluate checkpoint on the untouched test split and save reports & charts."""
    from sklearn.metrics import (  # noqa: PLC0415
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    device = get_device()
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    norm_meta = checkpoint["normalization"]
    input_size = tuple(int(x) for x in checkpoint["input_size"])

    test_transform = transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_meta["mean"], std=norm_meta["std"]),
        ]
    )

    test_dataset = BinaryDeepfakeDataset(
        split_dir=Path(processed_dir) / "test",
        transform=test_transform,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    y_true_list = []
    y_pred_list = []
    y_prob_fake_list = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true_list.extend(labels.numpy().tolist())
            y_pred_list.extend(preds.cpu().numpy().tolist())
            y_prob_fake_list.extend(probs[:, 1].cpu().numpy().tolist())

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)
    y_prob_fake = np.array(y_prob_fake_list)

    acc = float(accuracy_score(y_true, y_pred))
    precision_bin = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall_bin = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_bin = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_prob_fake)) if len(np.unique(y_true)) == 2 else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cls_report = classification_report(
        y_true,
        y_pred,
        target_names=["real (genuine)", "fake (potentially_manipulated)"],
        digits=4,
        zero_division=0,
    )

    _plot_confusion_matrix(cm, output_dir / "confusion_matrix.png")
    if len(np.unique(y_true)) == 2:
        _plot_roc_curve(y_true, y_prob_fake, roc_auc, output_dir / "roc_curve.png")

    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    report: Dict[str, Any] = {
        "model_name": checkpoint.get("model_name"),
        "model_version": checkpoint.get("model_version"),
        "architecture": checkpoint.get("architecture"),
        "best_epoch": checkpoint.get("best_epoch"),
        "input_size": list(input_size),
        "normalization": norm_meta,
        "class_to_idx": checkpoint.get("class_to_idx"),
        "idx_to_class": checkpoint.get("idx_to_class"),
        "test_counts": test_dataset.class_counts,
        "test_total": len(test_dataset),
        "metrics": {
            "accuracy": round(acc, 6),
            "precision_fake": round(precision_bin, 6),
            "recall_fake": round(recall_bin, 6),
            "f1_fake": round(f1_bin, 6),
            "precision_macro": round(precision_macro, 6),
            "recall_macro": round(recall_macro, 6),
            "f1_macro": round(f1_macro, 6),
            "roc_auc": round(roc_auc, 6),
        },
        "confusion_matrix": {
            "labels": ["real (0)", "fake (1)"],
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classification_report_text": cls_report,
        "disclaimer": DISCLAIMER,
    }

    (output_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Stage 4 Model Evaluation Report (Untouched Test Split)",
        "",
        "## Model Metadata",
        "",
        f"- **Architecture:** `{report['architecture']}`",
        f"- **Model name / version:** `{report['model_name']}` / `{report['model_version']}`",
        f"- **Best checkpoint epoch:** {report['best_epoch']}",
        f"- **Input size:** `{input_size[0]} × {input_size[1]}` RGB",
        f"- **Normalization (`{norm_meta['source']}`):** mean=`{norm_meta['mean']}`, std=`{norm_meta['std']}`",
        f"- **Class mapping:** `real (genuine) = 0`, `fake (potentially_manipulated) = 1`",
        f"- **Test images evaluated:** {report['test_total']:,} (`{report['test_counts']}`)",
        "",
        "## Test Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| **Accuracy** | {acc * 100:.2f}% ({acc:.4f}) |",
        f"| **Precision (Fake)** | {precision_bin * 100:.2f}% ({precision_bin:.4f}) |",
        f"| **Recall (Fake)** | {recall_bin * 100:.2f}% ({recall_bin:.4f}) |",
        f"| **F1-score (Fake)** | {f1_bin * 100:.2f}% ({f1_bin:.4f}) |",
        f"| **Macro Precision** | {precision_macro * 100:.2f}% ({precision_macro:.4f}) |",
        f"| **Macro Recall** | {recall_macro * 100:.2f}% ({recall_macro:.4f}) |",
        f"| **Macro F1-score** | {f1_macro * 100:.2f}% ({f1_macro:.4f}) |",
        f"| **ROC-AUC** | {roc_auc:.4f} |",
        "",
        "## Confusion Matrix",
        "",
        "|  | Predicted Real (0) | Predicted Fake (1) |",
        "| --- | ---: | ---: |",
        f"| **True Real (0)** | TN = {tn:,} | FP = {fp:,} |",
        f"| **True Fake (1)** | FN = {fn:,} | TP = {tp:,} |",
        "",
        "## Per-Class Classification Report",
        "",
        "```text",
        cls_report.strip(),
        "```",
        "",
        "## Visualisations",
        "",
        "- `training_curves.png`",
        "- `confusion_matrix.png`",
        "- `roc_curve.png`",
        "",
        "---",
        "",
        f"> **Disclaimer:** {DISCLAIMER}",
        "",
    ]
    (output_dir / "evaluation_report.md").write_text("\n".join(md), encoding="utf-8")

    print("\n=== Untouched Test Evaluation Complete ===")
    print(f"Accuracy: {acc * 100:.2f}% | Precision (Fake): {precision_bin:.4f} | Recall (Fake): {recall_bin:.4f} | F1 (Fake): {f1_bin:.4f} | ROC-AUC: {roc_auc:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved ResNet18 checkpoint on untouched test split.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_OUTPUT_DIR / "deepfake_model.pth")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    args = parser.parse_args()

    run_evaluation(
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
