# Google Colab GPU Training Guide (Stage 4 — No Google Drive Required)

This workflow runs **completely automatically** in Google Colab using a **single ZIP upload** — no Google Drive mounting or manual folder setup needed.

Because your local machine has CPU-only PyTorch (`cuda: False`), use a free **Google Colab T4 GPU**.

> **Important:** Stage 4 does **not** integrate the model into Flask (`backend/`) or modify `frontend/`. That is **Stage 5**.

---

## Step 1 — Create One Single ZIP Bundle on Windows

Open PowerShell inside your project root (`Multimedia_Deepfake_Detection`) and run this command. It packs **only** what Colab needs (`train`, `validation`, `test`, `normalization_config.json`, and the `training/` Python scripts — skipping `_staged`, `__pycache__`, and `.gitkeep`):

```powershell
cd C:\Users\pranj\.gemini\antigravity\scratch\Multimedia_Deepfake_Detection
python -c "
import zipfile
from pathlib import Path

root = Path('.')
out_zip = root / 'colab_stage4_bundle.zip'
count = 0

with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    # 1. Processed dataset splits (train, validation, test only)
    for split in ('train', 'validation', 'test'):
        for label in ('real', 'fake'):
            folder = root / 'dataset' / 'processed' / split / label
            for f in sorted(folder.iterdir()):
                if f.is_file() and f.name != '.gitkeep':
                    zf.write(f, arcname=f.relative_to(root).as_posix())
                    count += 1

    # 2. Stage 3 normalization config
    norm_cfg = root / 'dataset' / 'reports' / 'normalization_config.json'
    zf.write(norm_cfg, arcname=norm_cfg.relative_to(root).as_posix())

    # 3. Training scripts (skip outputs, tests, notebook, caches)
    for name in ('__init__.py', 'config.py', 'data_loader.py', 'model.py', 'train.py', 'evaluate.py'):
        script = root / 'training' / name
        zf.write(script, arcname=script.relative_to(root).as_posix())

print(f'Created {out_zip.name} with {count:,} images ({out_zip.stat().st_size / (1024*1024):.1f} MB)')
"
```

---

## Step 2 — Upload & Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Click **File → Upload notebook** and choose `training/Stage4_ResNet18_Training_Colab.ipynb`.
3. Click **Runtime → Change runtime type → T4 GPU → Save**.
4. Click **Runtime → Run all**.
5. When **Step 3** prompts you, upload **`colab_stage4_bundle.zip`**.

Everything after the upload runs **automatically**:
- Checks T4 GPU availability.
- Installs `scikit-learn`, `matplotlib`, `Pillow`, `numpy`.
- Extracts the ZIP safely (handles both Windows `\` and Linux `/` paths) and auto-organizes `dataset/processed/`, `normalization_config.json`, and `training/`.
- Verifies `train`, `validation`, and `test` folders, locked class mapping (`real=0/genuine`, `fake=1/potentially_manipulated`), and normalization settings.
- Trains pretrained **ResNet18** (`Dropout(0.3) -> Linear(512, 2)`) using **train & validation splits only** (early stopping, best checkpoint saved as `deepfake_model.pth`).
- Evaluates strictly on the **untouched `test` split**.
- Displays `evaluation_report.md`, `training_curves.png`, `confusion_matrix.png`, and `roc_curve.png`.
- Packages **all outputs** into **`stage4_model_outputs.zip`** and automatically starts downloading it to your PC!

---

## Step 3 — Save Downloaded Outputs Locally

Extract `stage4_model_outputs.zip` into:

```text
C:\Users\pranj\.gemini\antigravity\scratch\Multimedia_Deepfake_Detection\training\outputs\
```

Expected files:

| File | Contents |
| --- | --- |
| `deepfake_model.pth` | Trained ResNet18 `state_dict` + class mapping, architecture, input size, normalization, seed & validation metrics |
| `model_metadata.json` | Human-readable copy of checkpoint metadata |
| `training_history.json` | Epoch-by-epoch train/val loss, accuracy, learning rate & duration |
| `training_curves.png` | Loss & Accuracy curves with best-epoch marker |
| `evaluation_report.json` | Untouched test split metrics & confusion matrix |
| `evaluation_report.md` | Formatted Markdown evaluation report with disclaimer |
| `confusion_matrix.png` | 2×2 annotated test confusion matrix |
| `roc_curve.png` | Test ROC curve (positive class: Fake / Potentially Manipulated) |

> **Tip:** Once Colab downloads `stage4_model_outputs.zip`, you can delete `colab_stage4_bundle.zip` to save disk space. Do not delete `dataset/processed/` or `dataset/raw/`.
