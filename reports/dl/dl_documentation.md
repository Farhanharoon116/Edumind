# EduMind AI — Deep Learning (MNIST CNN) Documentation

**Model:** `edumind_mnist_cnn` (TensorFlow `2.16.2` / Keras `3.7.0`)  
**Dataset:** MNIST Handwritten Digits (`60,000` train / `10,000` test, `28×28` grayscale)  
**Notebook:** `notebooks/03_mnist_cnn.ipynb`  
**Saved Model:** `ml_artifacts/mnist_cnn.keras` (`2.6 MB`, `225,034` parameters)  
**Prediction Service:** `apps/ai_services/dl/predictor.py`  
**Django Page:** `/ai/digit-recognition/` (`apps/ai_services/views.py` + `templates/ai_services/digit_recognition.html`)

---

## 1. CNN Architecture & Layer Purpose

| Layer | Configuration | Purpose |
| :--- | :--- | :--- |
| `Input` | `(28, 28, 1)` | Single-channel grayscale digit image |
| `Conv2D` (`conv1`) | `32` filters, `3×3`, `ReLU` | Detects basic edges, lines, and strokes |
| `MaxPooling2D` (`pool1`) | `2×2` pool | Halves spatial size and improves shift invariance |
| `Conv2D` (`conv2`) | `64` filters, `3×3`, `ReLU` | Captures curves, loops, and digit shapes |
| `MaxPooling2D` (`pool2`) | `2×2` pool | Further reduces feature map dimensions |
| `Flatten` | — | Converts 2D feature maps to a 1D vector |
| `Dropout` (`dropout1`) | `0.3` | Regularizes training to reduce overfitting |
| `Dense` (`dense1`) | `128` units, `ReLU` | Combines extracted features for classification |
| `Dropout` (`dropout2`) | `0.3` | Additional regularization before final layer |
| `Dense` (`output`) | `10` units, `Softmax` | Outputs probabilities for digits `0–9` |

- **Optimizer:** `adam`
- **Loss Function:** `sparse_categorical_crossentropy` (integer labels `0–9`)
- **Training Setup:** `batch_size=128`, `validation_split=0.10`, `epochs=6` with `EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)`

---

## 2. Verified Evaluation Results (Test Set, `n = 10,000`)

| Metric | Value |
| :--- | :---: |
| **Test Accuracy** | **`0.9892` (`98.92%`)** |
| **Test Loss** | **`0.0306`** |
| **Final Train Accuracy** | `0.9867` |
| **Final Validation Accuracy** | `0.9908` |
| **Macro Avg Precision / Recall / F1** | `0.9892` / `0.9891` / `0.9891` |

Full per-digit metrics are stored in `reports/dl/classification_report.csv`, and the full 10×10 confusion matrix is in `ml_artifacts/dl_metrics.json` and `reports/dl/03_confusion_matrix.png`.

---

## 3. Image Preprocessing Consistency (Django ↔ MNIST)
Uploaded images go through `preprocess_for_mnist()` in `apps/ai_services/dl/predictor.py`:
1. Validates file extension (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`), size (`<= 5 MB`), and image integrity.
2. Composites transparent PNGs onto a white background before converting to grayscale (`L`).
3. **Auto-invert:** If mean brightness `> 127` (dark ink on white paper/canvas), inverts the image to match MNIST's **white digit on black background**.
4. Resizes to **`28×28`** with `LANCZOS` resampling.
5. Normalizes pixel values to **`[0.0, 1.0]`** (`float32 / 255.0`).
6. Reshapes to **`(1, 28, 28, 1)`** matching the CNN input layer.

---

## 4. Environment Compatibility Note
TensorFlow `2.16.2` on macOS `x86_64` (Python `3.12`) requires:
- `numpy<2.0` (`1.26.4`)
- `keras>=3.3,<3.8` (`3.7.0`, avoids Keras 3.16 `model.save` NumPy 1.x bug)
- `pandas>=2.2,<2.3` (`2.2.3`)
- `matplotlib<3.10` (`3.9.4`)

---

## 5. Deliverables & Charts
- `notebooks/03_mnist_cnn.ipynb` (executed)
- `ml_artifacts/mnist_cnn.keras` & `ml_artifacts/dl_metrics.json`
- `apps/ai_services/dl/predictor.py` (`predict_handwritten_digit(image)`)
- `apps/ai_services/views.py`, `apps/ai_services/urls.py`, `templates/ai_services/digit_recognition.html`
- Charts (in `reports/dl/` and mirrored in `static/charts/dl_*.png`):
  - `01_mnist_samples.png`
  - `02_training_curves.png`
  - `03_confusion_matrix.png`
  - `04_sample_predictions.png`
