# Deepfake Image Detection

A binary CNN classifier that distinguishes **real** from **AI-generated (fake)** face images, built with PyTorch. Includes a custom CNN architecture, a ResNet18 transfer learning variant, and an interactive **Gradio demo**.

---

## Overview

| | |
|---|---|
| **Task** | Binary classification — Real vs Fake faces |
| **Framework** | PyTorch |
| **Dataset** | [Deepfake and Real Images — Kaggle](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) |
| **Input size** | 128 × 128 RGB |
| **Models** | Custom CNN · ResNet18 (transfer learning) |
| **Demo** | Gradio web interface |

---

## 🎬 Demo

> Upload a face image and the model returns a **Real / Fake verdict** with confidence scores.

<video src="https://github.com/user-attachments/assets/a66adb95-a390-4b0d-a190-e3f9e2142a34" controls width="700"></video>
---

## Model Architecture

### Custom CNN (`DeepfakeCNN`)

```
Input (3 × 128 × 128)
  ↓
Conv Block 1 — Conv2d(3→32)   + BatchNorm + ReLU + MaxPool
Conv Block 2 — Conv2d(32→64)  + BatchNorm + ReLU + MaxPool + Dropout2d(0.25)
Conv Block 3 — Conv2d(64→128) + BatchNorm + ReLU + MaxPool + Dropout2d(0.25)
  ↓
AdaptiveAvgPool2d → Flatten
FC(128→64) + ReLU + Dropout(0.5)
FC(64→1) → Sigmoid
```

### Transfer Learning — ResNet18
Pretrained on ImageNet. Backbone frozen — only the custom classification head is fine-tuned (5 epochs).

> ⚠️ Note: ResNet18 converged at ~49% accuracy (random chance), likely due to the frozen backbone being trained with a high learning rate on a small head. The custom CNN significantly outperforms it on this task.

---

## 📊 Results

| Model | Test Accuracy |
|---|---|
| **Custom CNN** | **80.00%** |
| ResNet18 (transfer) | ~49% (underfit) |

### Classification Report — Custom CNN

```
              precision    recall  f1-score   support

        Fake     0.86      0.72      0.78      5492
        Real     0.76      0.88      0.81      5413

    accuracy                         0.80     10905
   macro avg     0.81      0.80      0.80     10905
weighted avg     0.81      0.80      0.80     10905
```

### Confusion Matrix

|  | Predicted Fake | Predicted Real |
|---|---|---|
| **True Fake** | 3961 ✅ | 1531 ❌ |
| **True Real** | 663 ❌ | 4750 ✅ |

The model is **better at catching real images** (recall 0.88) than fake ones (recall 0.72), meaning it misses some fakes but rarely flags a real image as fake.

---

## Gradio Demo

The last cell launches an interactive Gradio interface:

```python
demo.launch(share=True)   # generates a public URL
```

- Upload any face image (real photo or AI-generated)
- Get a **REAL ✅ / FAKE 🚨** verdict with confidence scores
- `share=True` gives a public link when running on Kaggle

---

## Training Details

| Parameter | Value |
|---|---|
| Optimizer | Adam (lr=1e-4, weight_decay=1e-4) |
| Loss | BCEWithLogitsLoss |
| Batch size | 32 |
| Max epochs | 20 (early stopping, patience=5) |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |

**Data augmentation (train only):** horizontal flip · rotation ±10° · color jitter

---

## Notebook Walkthrough

| Step | Description |
|---|---|
| 1 | Setup & device configuration |
| 2 | Dataset exploration & sample visualization |
| 3 | Transforms & DataLoaders |
| 4 | Custom CNN architecture |
| 5 | Training loop with early stopping |
| 6 | Training curves (accuracy & loss) |
| 7 | Test set evaluation + confusion matrix |
| 8 | Visual prediction grid |
| Bonus | ResNet18 transfer learning (5 epochs) |
| Demo | Gradio web interface |

