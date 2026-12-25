# Stage 4 Model Evaluation Report (Untouched Test Split)

## Model Metadata

- **Architecture:** `resnet18`
- **Model name / version:** `ImageDeepfakeClassifier` / `1.0`
- **Best checkpoint epoch:** 13
- **Input size:** `224 × 224` RGB
- **Normalization (`imagenet`):** mean=`[0.485, 0.456, 0.406]`, std=`[0.229, 0.224, 0.225]`
- **Class mapping:** `real (genuine) = 0`, `fake (potentially_manipulated) = 1`
- **Test images evaluated:** 970 (`{'real': 470, 'fake': 500}`)

## Test Metrics

| Metric | Value |
| --- | ---: |
| **Accuracy** | 96.08% (0.9608) |
| **Precision (Fake)** | 96.39% (0.9639) |
| **Recall (Fake)** | 96.00% (0.9600) |
| **F1-score (Fake)** | 96.19% (0.9619) |
| **Macro Precision** | 96.07% (0.9607) |
| **Macro Recall** | 96.09% (0.9609) |
| **Macro F1-score** | 96.08% (0.9608) |
| **ROC-AUC** | 0.9929 |

## Confusion Matrix

|  | Predicted Real (0) | Predicted Fake (1) |
| --- | ---: | ---: |
| **True Real (0)** | TN = 452 | FP = 18 |
| **True Fake (1)** | FN = 20 | TP = 480 |

## Per-Class Classification Report

```text
precision    recall  f1-score   support

                real (genuine)     0.9576    0.9617    0.9597       470
fake (potentially_manipulated)     0.9639    0.9600    0.9619       500

                      accuracy                         0.9608       970
                     macro avg     0.9607    0.9609    0.9608       970
                  weighted avg     0.9608    0.9608    0.9608       970
```

## Visualisations

- `training_curves.png`
- `confusion_matrix.png`
- `roc_curve.png`

---

> **Disclaimer:** Evaluation metrics reflect performance on this specific benchmark test split only and do not guarantee real-world deepfake detection reliability against unseen generators, heavy compression, or out-of-domain media.
