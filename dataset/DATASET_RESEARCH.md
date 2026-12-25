# Dataset Research Report — Image Deepfake Detection MVP

This report documents four free, publicly available datasets evaluated for **Stage 3** of the **Multimedia Deepfake Detection System** (image-only MVP).

All figures below come from published dataset documentation and peer-reviewed papers. No statistics have been invented or extrapolated, and **no claim is made that accuracy on any benchmark dataset guarantees real-world deepfake detection reliability**.

---

## Comparison Summary

| Dataset | Real Images | Fake Images | Total | Native Resolution | Formats | License (check upstream) | Primary Suitability |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| **140k Real and Fake Faces** (`xhlulu`) | 70,000 | 70,000 | 140,000 | `256 × 256` px | JPG | Kaggle: *Other (specified in description)* — verify upstream FFHQ / research terms | **Strong primary candidate** for face deepfake MVP |
| **RVF10k** (`sachchitkunichetty`) | 5,000 | 5,000 | 10,000 | `256 × 256` px | JPG / PNG | Referenced as CC BY 4.0 / CC BY-NC-SA 4.0 (verify Kaggle listing) | **Best fast prototyping subset** for Google Colab free tier |
| **CIFAKE** (`birdy654`) | 60,000 | 60,000 | 120,000 | `32 × 32` px | JPG | Kaggle: MIT (also check upstream CIFAR-10 / paper terms) | Good for **AI-generated object/scene** experiments; too low-res for portrait deepfakes |
| **Real & Fake Face Detection** (`ciplab`, Yonsei Univ.) | 1,081 | 960 | 2,041 | `~600 × 600` px | JPG | CC-BY-NC-SA 4.0 (educational/non-commercial research) | Good **external test / Photoshop manipulation** check; too small alone for training |

> **Important Leakage Warning:** Both **140k Real and Fake Faces** and **RVF10k** draw real images from **NVIDIA FFHQ** and fake images from **StyleGAN** (Bojan Tunguz's *1 Million Fake Faces*). **Do NOT combine them across train and test splits** without deduplication and source-group isolation, or near-identical/overlapping images will cause severe train/test leakage.

---

## Detailed Dataset Profiles

### 1. 140k Real and Fake Faces
- **Source:** Kaggle — `xhlulu/140k-real-and-fake-faces`
- **Purpose:** Binary classification of real human faces vs. GAN-generated synthetic faces.
- **Counts:** **70,000 real** (sourced from NVIDIA Flickr-Faces-HQ / FFHQ-derived real face collections) and **70,000 fake** (sampled from Bojan Tunguz's *1 Million Fake Faces*, generated with **StyleGAN**). Total: **140,000 images**.
- **Format & Resolution:** Uniformly resized to **256 × 256 px** (`.jpg`), organized into pre-made train / validation / test directories on Kaggle. *(Our pipeline can re-split reproducibly from `dataset/raw/` using stratified 70/15/15 splits with deduplication.)*
- **Licensing & Restrictions:** Listed on Kaggle as *"Other (specified in description)"*. Because upstream sources are research collections (FFHQ / Flickr-based imagery and StyleGAN outputs), usage should remain strictly **educational, academic, and non-commercial research**, and you must inspect the live Kaggle description before redistribution or publication.
- **Limitations:**
  - Single synthetic generator family (**StyleGAN**): models trained only here may generalize poorly to modern diffusion models (e.g., Stable Diffusion, Midjourney, Flux), face-swap deepfakes, or heavily compressed social-media photos.
  - Pre-cropped portrait faces only; does not represent full-scene manipulations or non-face AI-generated images.
- **Suitability:** **High (Primary Recommended Training Dataset)** for a B.Tech image-only MVP focused on face deepfakes, because `256 × 256` resolution matches standard `224 × 224` CNN/transfer-learning inputs (ResNet, EfficientNet, MobileNet) cleanly without severe upscaling blur.

---

### 2. RVF10k (Real vs Fake Faces — 10k)
- **Source:** Kaggle — `sachchitkunichetty/rvf10k`
- **Purpose:** Compact balanced binary dataset for fast deepfake/synthetic face detection prototyping.
- **Counts:** **5,000 real** (FFHQ) and **5,000 fake** (StyleGAN / *1 Million Fake Faces*). Total: **10,000 images**.
- **Format & Resolution:** **256 × 256 px**, `.jpg` / `.png`.
- **Licensing & Restrictions:** Derivative compilations from FFHQ/StyleGAN are commonly listed under **CC BY 4.0** or **CC BY-NC-SA 4.0** for academic/non-commercial research. Always confirm the exact license tag on the Kaggle dataset page before citing or redistributing.
- **Limitations:**
  - Same single-generator bias (**StyleGAN**) and face-only scope as 140k.
  - Smaller training diversity than the full 140k dataset.
- **Suitability:** **High (Recommended for Stage 3 Pipeline Verification & Fast Colab Iteration)** because it downloads and preprocesses rapidly within Google Colab free-tier disk and GPU time limits.

---

### 3. CIFAKE: Real and AI-Generated Synthetic Images
- **Source:** Kaggle — `birdy654/cifake-real-and-ai-generated-synthetic-images`  
  Paper: Bird, J. J., & Lotfi, A. (2024), *"CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images"*, *IEEE Access*.
- **Purpose:** Distinguishing real photographs from **Stable Diffusion v1.4** synthetic images across 10 everyday object classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).
- **Counts:** **60,000 real** (CIFAR-10) and **60,000 fake** (Stable Diffusion v1.4). Total: **120,000 images** (default Kaggle layout: 100,000 train / 20,000 test).
- **Format & Resolution:** **32 × 32 px** RGB, stored primarily as `.jpg`.
- **Licensing & Restrictions:** Published on Kaggle under the **MIT License** (matching CIFAR-10 lineage); verify citation/attribution requirements in the linked IEEE Access paper.
- **Limitations:**
  - Extremely low **`32 × 32` resolution**: resizing up to `224 × 224` introduces severe interpolation blur and loses high-frequency artefacts present in real-world photos.
  - Older diffusion generator (**Stable Diffusion v1.4**); does not reflect newer diffusion/editing tools.
  - Not focused on human faces or face-swap deepfakes.
- **Suitability:** **Moderate (Secondary / General Synthetic Experimentation)**. Good as a lightweight benchmark for diffusion-vs-real object classification, but **less representative** of typical suspicious portraits uploaded to this web application than 256×256 face datasets.

---

### 4. Real and Fake Face Detection (CIPLAB @ Yonsei University)
- **Source:** Kaggle — `ciplab/real-and-fake-face-detection`
- **Purpose:** Detecting expert-created Photoshop facial composites (swapped eyes, nose, mouth) labeled across *easy*, *mid*, and *hard* difficulty levels.
- **Counts:** **1,081 real** and **960 fake**. Total: **2,041 images**.
- **Format & Resolution:** Typically **`600 × 600` px**, `.jpg`.
- **Licensing & Restrictions:** Commonly cited under **CC-BY-NC-SA 4.0** (non-commercial academic/research use with attribution and share-alike). Verify live Kaggle metadata prior to use.
- **Limitations:**
  - Very small dataset (**2,041 images**) — prone to overfitting if used alone to train deep neural networks.
  - Focuses on manual Photoshop composites rather than modern GAN/diffusion generation.
- **Suitability:** **Moderate (Strong Secondary Evaluation / Fine-Tuning Complement)** for testing whether a detector flags edited/composited faces alongside AI-generated faces.

---

## Recommendation for Stage 4 (After Your Approval)

1. **Recommended MVP primary dataset:** **RVF10k** for initial fast end-to-end validation in Google Colab, then scale up to **140k Real and Fake Faces** (or a balanced subset, e.g., 20k–40k) if Colab runtime permits.
2. **Optional cross-domain sanity check:** Evaluate the trained model separately on **CIPLAB Real & Fake Face Detection** (Photoshop composites) without mixing it into the training set, to measure generalization honestly and document real limitations on `about.html`.
3. **Important transparency note:** Always state in project documentation and viva presentations that **in-dataset test accuracy (e.g., on StyleGAN/FFHQ or CIFAKE) does not represent universal real-world deepfake detection accuracy**, especially against unseen AI generators, screenshots, heavy JPEG compression, and face swaps.
