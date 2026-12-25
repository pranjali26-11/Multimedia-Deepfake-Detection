# Dataset Analysis Report

## Overview

- **Total raw files scanned:** 6,649
- **Total accepted images:** 6,465
- **Real images:** 3,133
- **Fake images:** 3,332
- **Total rejected files:** 184 *(logged in `rejected_files.csv`)*
- **Corrupted images detected:** 0
- **Duplicate images detected (exact + cross-class + near):** 184

## Original Image Dimensions

| Metric | Width (px) | Height (px) |
| --- | ---: | ---: |
| Min | 256 | 256 |
| Max | 256 | 256 |
| Mean | 256.0 | 256.0 |
| Median | 256.0 | 256.0 |

- **Processed size (RGB):** `224 × 224` px
- **Original formats:** `{'JPEG': 6465}`
- **Original color modes:** `{'RGB': 6465}`

## Train / Validation / Test Distribution

| Split | Real | Fake | Total |
| --- | ---: | ---: | ---: |
| Train | 2,193 | 2,332 | 4,525 |
| Validation | 470 | 500 | 970 |
| Test | 470 | 500 | 970 |

## Rejected Files Breakdown

`{'NEAR_DUPLICATE': 184}`

## Normalization Configuration (Training Split Only)

- **Training RGB mean:** `[0.521195, 0.426396, 0.381288]`
- **Training RGB std:** `[0.27539, 0.250163, 0.250893]`
- **ImageNet default mean:** `[0.485, 0.456, 0.406]`
- **ImageNet default std:** `[0.229, 0.224, 0.225]`

## Class Distribution Chart

![Class Distribution](class_distribution.png)

---

> **Disclaimer:** Benchmark dataset statistics and future validation accuracy do not guarantee real-world deepfake detection reliability against unseen generators, heavy compression, or out-of-domain media.
