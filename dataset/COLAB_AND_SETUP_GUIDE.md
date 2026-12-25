# Dataset Download, Setup & Google Colab Guide (Stage 3)

This guide explains how to download a free public dataset from Kaggle, organize it inside `dataset/raw/`, and run the **Stage 3 preprocessing, splitting, and analysis pipeline** either locally on Windows or in Google Colab.

> **Important:** Stage 3 does **not** train any model and does **not** touch `frontend/` or `backend/`. Always keep `dataset/raw/` unchanged after downloading.

---

## Required Raw Directory Layout

```text
dataset/
├── raw/
│   ├── real/       <-- place ALL raw real images here (subfolders allowed)
│   └── fake/       <-- place ALL raw fake/manipulated images here (subfolders allowed)
├── processed/
│   ├── train/
│   │   ├── real/
│   │   └── fake/
│   ├── validation/
│   │   ├── real/
│   │   └── fake/
│   └── test/
│       ├── real/
│       └── fake/
└── reports/        <-- auto-generated manifests, rejected CSV, normalization JSON, report & chart
```

> **Tip for preventing source leakage:** If your images come from different subjects, videos, or source collections, keep them inside named subfolders under `dataset/raw/real/<group_name>/` and `dataset/raw/fake/<group_name>/` (or pass `--group-regex` to `split_dataset.py`). The splitter will keep every image from the same group in the **same split** (`train`, `validation`, or `test`).

---

## Option A: Local Windows Setup

### 1. Install Dataset Dependencies

```powershell
cd C:\Users\pranj\.gemini\antigravity\scratch\Multimedia_Deepfake_Detection
python -m pip install -r dataset\requirements.txt
```

### 2. Download a Dataset from Kaggle

Using your browser (no paid API required — just a free Kaggle account):

- **Recommended fast start:** **RVF10k** — `https://www.kaggle.com/datasets/sachchitkunichetty/rvf10k`
- **Recommended full face MVP:** **140k Real and Fake Faces** — `https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces`
- **Alternative (low-res SD v1.4 objects):** **CIFAKE** — `https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images`
- **Optional external eval (Photoshop composites):** **CIPLAB** — `https://www.kaggle.com/datasets/ciplab/real-and-fake-face-detection`

Or using the optional Kaggle CLI (after placing your free `kaggle.json` API token in `%USERPROFILE%\.kaggle\kaggle.json`):

```powershell
pip install kaggle
kaggle datasets download -d sachchitkunichetty/rvf10k -p dataset\_downloads --unzip
```

### 3. Copy Images into `dataset/raw/real/` and `dataset/raw/fake/`

Copy **only the image files** (keeping original subfolders if grouping by source) into:
- `dataset\raw\real\`
- `dataset\raw\fake\`

*(Do not edit or overwrite the original download archive.)*

### 4. Run the Full Stage 3 Pipeline

```powershell
cd C:\Users\pranj\.gemini\antigravity\scratch\Multimedia_Deepfake_Detection
python -m dataset.scripts.run_pipeline --input-size 224 --seed 42
```

Useful optional flags:
- `--dhash-threshold 4` — also flag near-duplicate images via 64-bit perceptual dHash (`-1` disables near-duplicate check; exact SHA-256 duplicate check is **always ON**).
- `--max-per-class 2500` — process a deterministic balanced subset per class for fast prototyping.
- `--group-regex "^(vid\d+)_"` — extract group IDs from filenames so related frames/images never leak across splits.
- `--output-format jpg` or `png` — format for processed images (default: `jpg`, quality `95`).

You can also run each step individually:

```powershell
python -m dataset.scripts.preprocess --input-size 224
python -m dataset.scripts.split_dataset --seed 42 --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15
python -m dataset.scripts.analyze_dataset
```

---

## Option B: Google Colab Setup (Free Tier Compatible)

Run the cells below in a new Google Colab notebook:

### Cell 1 — Mount Google Drive & Set Project Folder

```python
from google.colab import drive
drive.mount("/content/drive")

import os
PROJECT_DIR = "/content/drive/MyDrive/Multimedia_Deepfake_Detection"
os.makedirs(PROJECT_DIR, exist_ok=True)
%cd $PROJECT_DIR
```

*(Upload the `dataset/scripts/` folder and `dataset/requirements.txt` into `PROJECT_DIR/dataset/`, or clone your GitHub repository.)*

### Cell 2 — Install Dependencies & Configure Free Kaggle API

```python
!pip install -q -r dataset/requirements.txt kaggle

from google.colab import files
print("Upload your free kaggle.json token from Kaggle -> Account -> Create New Token")
uploaded = files.upload()

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
```

### Cell 3 — Download & Extract Dataset into `/content/dataset_raw`

```python
# Example: RVF10k (swap slug for xhlulu/140k-real-and-fake-faces if desired)
!kaggle datasets download -d sachchitkunichetty/rvf10k -p /content/download --unzip

# Verify extracted folder structure before copying into dataset/raw/real and dataset/raw/fake
!find /content/download -maxdepth 3 -type d
```

Copy the extracted `real` and `fake` folders into `dataset/raw/real/` and `dataset/raw/fake/`:

```python
import shutil
from pathlib import Path

raw_real = Path("dataset/raw/real")
raw_fake = Path("dataset/raw/fake")
raw_real.mkdir(parents=True, exist_ok=True)
raw_fake.mkdir(parents=True, exist_ok=True)

# Adjust source paths below to match the output of `!find /content/download -maxdepth 3 -type d`
# Example (copying preserving split/source subfolders for group tracking):
# for split_name in ["train", "valid"]:
#     src_r = Path(f"/content/download/rvf10k/{split_name}/real")
#     src_f = Path(f"/content/download/rvf10k/{split_name}/fake")
#     if src_r.exists():
#         shutil.copytree(src_r, raw_real / split_name, dirs_exist_ok=True)
#     if src_f.exists():
#         shutil.copytree(src_f, raw_fake / split_name, dirs_exist_ok=True)
```

### Cell 4 — Run Preprocessing, Splitting & Analysis Report

```python
!python -m dataset.scripts.run_pipeline \
    --dataset-root dataset \
    --input-size 224 \
    --seed 42 \
    --dhash-threshold 4
```

### Cell 5 — Inspect Generated Report & Chart

```python
from IPython.display import Image, Markdown, display

display(Markdown(open("dataset/reports/dataset_analysis_report.md").read()))
display(Image("dataset/reports/class_distribution.png"))
```

---

## Generated Output Files (`dataset/reports/`)

| File | Description |
| --- | --- |
| `preprocessed_manifest.csv` | Every accepted image (source path, staged path, label, group ID, SHA-256, dHash, original & resized dimensions, format) |
| `rejected_files.csv` | Every rejected image with explicit reason (`UNSUPPORTED_FORMAT`, `CORRUPTED_IMAGE`, `EXACT_DUPLICATE`, `CROSS_CLASS_DUPLICATE`, `NEAR_DUPLICATE`, etc.) — **nothing is silently discarded** |
| `split_manifest.csv` | Final `train` / `validation` / `test` assignment with group & hash leakage checks |
| `normalization_config.json` | ImageNet transfer-learning normalization defaults **plus** channel mean/std computed strictly from the **training split only** |
| `dataset_analysis_report.json` | Machine-readable statistics for documentation and future notebooks |
| `dataset_analysis_report.md` | Human-readable summary report |
| `class_distribution.png` | High-resolution chart of Real vs Fake totals and Train/Validation/Test distribution |
