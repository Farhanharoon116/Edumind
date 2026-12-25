"""Build the complete, executable EduMind AI Deep Learning (MNIST CNN) Notebook.

Creates notebooks/03_mnist_cnn.ipynb covering:
  - Phase 1: Load & inspect MNIST, sample visualization, normalize & reshape
  - Phase 2: Lightweight CNN with Conv2D, ReLU, MaxPooling, Dropout, Flatten, Dense, Softmax
  - Phase 3: Training with validation split + EarlyStopping
  - Phase 4: Test accuracy/loss, confusion matrix, classification report, sample predictions
  - Save model to ml_artifacts/mnist_cnn.keras + metrics JSON + charts

Run:
  .venv/bin/python scripts/build_dl_notebook.py
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/03_mnist_cnn.ipynb
"""

from pathlib import Path
import json


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


cells = [
    md(
        """# EduMind AI — Deep Learning: MNIST Handwritten Digit Recognition (CNN)

**Project:** AI-Powered Smart Education Platform (`EduMind AI`) — SMIT Final Examination  
**Dataset:** MNIST Handwritten Digits (`keras.datasets.mnist`, 60,000 train / 10,000 test, `28×28` grayscale)  
**Framework:** TensorFlow / Keras

### CNN Architecture Purpose (Exam-Friendly Summary)
| Layer | Output / Params | Purpose |
| :--- | :--- | :--- |
| `Conv2D(32, (3,3), relu)` | 32 feature maps | Detects low-level visual edges and strokes |
| `MaxPooling2D((2,2))` | Downsamples 2× | Shrinks spatial size & adds small shift invariance |
| `Conv2D(64, (3,3), relu)` | 64 feature maps | Learns higher-level curves, loops, and digit parts |
| `MaxPooling2D((2,2))` | Downsamples 2× | Further reduces computation and overfitting |
| `Flatten()` | 1D feature vector | Converts 2D feature maps into input for Dense layers |
| `Dropout(0.3)` | Regularization | Randomly drops 30% of neurons during training to reduce overfitting |
| `Dense(128, relu)` | Hidden classifier | Combines learned visual features for classification |
| `Dropout(0.3)` | Regularization | Prevents co-adaptation before final output |
| `Dense(10, softmax)` | 10 probabilities | Outputs probability distribution across digits `0–9` |
"""
    ),
    code(
        """from pathlib import Path
import json
import os
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, classification_report

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

sns.set_theme(style="whitegrid", font_scale=1.02)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

cwd = Path.cwd().resolve()
PROJECT_ROOT = cwd.parent if cwd.name == "notebooks" else cwd
ARTIFACT_DIR = PROJECT_ROOT / "ml_artifacts"
REPORT_DIR = PROJECT_ROOT / "reports" / "dl"
CHARTS_DIR = PROJECT_ROOT / "static" / "charts"

for d in (ARTIFACT_DIR, REPORT_DIR, CHARTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

def save_fig(fig, filename: str):
    fig.savefig(REPORT_DIR / filename)
    fig.savefig(CHARTS_DIR / f"dl_{filename}")

print("TensorFlow version:", tf.__version__)
print("Project root:", PROJECT_ROOT)
"""
    ),
    md(
        """## Phase 1: Data Preparation (MNIST)

- Load MNIST (`x_train, y_train, x_test, y_test`).
- Inspect shapes, pixel ranges, and class balance.
- Visualize sample digits.
- Normalize pixel values from `[0, 255]` to `[0.0, 1.0]`.
- Reshape from `(N, 28, 28)` to `(N, 28, 28, 1)` (explicit grayscale channel for `Conv2D`).
- Use integer labels (`0–9`) with `sparse_categorical_crossentropy`.
"""
    ),
    code(
        """(x_train_raw, y_train), (x_test_raw, y_test) = keras.datasets.mnist.load_data()

print(f"x_train shape: {x_train_raw.shape} | y_train shape: {y_train.shape} | dtype: {x_train_raw.dtype}")
print(f"x_test  shape: {x_test_raw.shape} | y_test  shape: {y_test.shape} | dtype: {x_test_raw.dtype}")
print(f"Pixel range: [{x_train_raw.min()}, {x_train_raw.max()}]")
print("Unique classes:", np.unique(y_train).tolist())
print("Class counts (train):", dict(zip(*np.unique(y_train, return_counts=True))))

# Visualize 12 sample digits
fig, axes = plt.subplots(2, 6, figsize=(11, 4))
for idx, ax in enumerate(axes.flatten()):
    ax.imshow(x_train_raw[idx], cmap="gray")
    ax.set_title(f"Label: {y_train[idx]}", fontweight="bold")
    ax.axis("off")
fig.suptitle("Phase 1: Sample MNIST Handwritten Digits (White on Black)", fontweight="bold")
plt.tight_layout()
save_fig(fig, "01_mnist_samples.png")
plt.show()

# Normalize to [0, 1] and reshape to (N, 28, 28, 1)
x_train = (x_train_raw.astype("float32") / 255.0)[..., np.newaxis]
x_test = (x_test_raw.astype("float32") / 255.0)[..., np.newaxis]

print(f"\\nProcessed x_train: {x_train.shape}, range [{x_train.min():.1f}, {x_train.max():.1f}]")
print(f"Processed x_test : {x_test.shape}, range [{x_test.min():.1f}, {x_test.max():.1f}]")
"""
    ),
    md(
        """## Phase 2: Build the CNN Architecture"""
    ),
    code(
        """model = keras.Sequential(
    [
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu", name="conv1"),
        layers.MaxPooling2D(pool_size=(2, 2), name="pool1"),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu", name="conv2"),
        layers.MaxPooling2D(pool_size=(2, 2), name="pool2"),
        layers.Flatten(name="flatten"),
        layers.Dropout(0.3, name="dropout1"),
        layers.Dense(128, activation="relu", name="dense1"),
        layers.Dropout(0.3, name="dropout2"),
        layers.Dense(10, activation="softmax", name="output"),
    ],
    name="edumind_mnist_cnn",
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()
"""
    ),
    md(
        """## Phase 3: Train the CNN

We use `validation_split=0.10` (54,000 train / 6,000 validation), `batch_size=128`, up to `6` epochs with `EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)` — lightweight and fast on CPU.
"""
    ),
    code(
        """early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True,
    verbose=1,
)

history = model.fit(
    x_train,
    y_train,
    batch_size=128,
    epochs=6,
    validation_split=0.10,
    callbacks=[early_stop],
    verbose=2,
)

# Plot training vs validation accuracy and loss curves
hist = history.history
epochs_ran = range(1, len(hist["loss"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(epochs_ran, hist["accuracy"], marker="o", label="Train Accuracy")
axes[0].plot(epochs_ran, hist["val_accuracy"], marker="s", label="Validation Accuracy")
axes[0].set_title("CNN Training vs Validation Accuracy", fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].set_xticks(list(epochs_ran))
axes[0].legend()

axes[1].plot(epochs_ran, hist["loss"], marker="o", label="Train Loss")
axes[1].plot(epochs_ran, hist["val_loss"], marker="s", label="Validation Loss")
axes[1].set_title("CNN Training vs Validation Loss", fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].set_xticks(list(epochs_ran))
axes[1].legend()

plt.tight_layout()
save_fig(fig, "02_training_curves.png")
plt.show()
"""
    ),
    md(
        """## Phase 4: Evaluate on Test Set & Save Artifacts"""
    ),
    code(
        """test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Loss    : {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")

y_proba = model.predict(x_test, verbose=0)
y_pred = np.argmax(y_proba, axis=1)

# Classification report
report_text = classification_report(y_test, y_pred, digits=4)
print("\\nClassification Report (Digits 0–9):")
print(report_text)

report_dict = classification_report(y_test, y_pred, output_dict=True)
pd.DataFrame(report_dict).T.round(4).to_csv(REPORT_DIR / "classification_report.csv")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(8.2, 6.8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, annot_kws={"size": 9}, ax=ax)
ax.set_title(f"MNIST CNN Confusion Matrix (Test Accuracy = {test_acc*100:.2f}%)", fontweight="bold")
ax.set_xlabel("Predicted Digit")
ax.set_ylabel("Actual Digit")
plt.tight_layout()
save_fig(fig, "03_confusion_matrix.png")
plt.show()

# Sample predictions grid (10 correct + 2 misclassified if any)
mis_idx = np.where(y_pred != y_test)[0][:2]
ok_idx = np.where(y_pred == y_test)[0][:10]
show_idx = np.concatenate([ok_idx, mis_idx])

fig, axes = plt.subplots(2, 6, figsize=(12, 4.5))
for ax, idx in zip(axes.flatten(), show_idx):
    ax.imshow(x_test_raw[idx], cmap="gray")
    conf = float(y_proba[idx, y_pred[idx]]) * 100
    is_ok = y_pred[idx] == y_test[idx]
    color = "#15803d" if is_ok else "#dc2626"
    ax.set_title(f"T:{y_test[idx]} P:{y_pred[idx]}\\n({conf:.1f}%)", color=color, fontsize=9, fontweight="bold")
    ax.axis("off")
fig.suptitle("Sample Test Predictions (Green = Correct, Red = Misclassified)", fontweight="bold")
plt.tight_layout()
save_fig(fig, "04_sample_predictions.png")
plt.show()

# Save model artifact
model_path = ARTIFACT_DIR / "mnist_cnn.keras"
model.save(model_path)
print("Saved CNN model:", model_path)

# Save one sample MNIST digit PNG for Django service testing
from PIL import Image
sample_digit_path = REPORT_DIR / "sample_digit_7.png"
digit_7_idx = int(np.where(y_test == 7)[0][0])
Image.fromarray(x_test_raw[digit_7_idx]).save(sample_digit_path)
print("Saved sample digit image for testing:", sample_digit_path)

# Save DL metrics JSON
dl_metrics = {
    "model_name": "edumind_mnist_cnn",
    "dataset": "MNIST Handwritten Digits (keras.datasets.mnist)",
    "train_samples": int(len(x_train)),
    "test_samples": int(len(x_test)),
    "input_shape": [28, 28, 1],
    "num_classes": 10,
    "epochs_trained": len(hist["loss"]),
    "batch_size": 128,
    "validation_split": 0.10,
    "total_params": int(model.count_params()),
    "test_loss": round(float(test_loss), 4),
    "test_accuracy": round(float(test_acc), 4),
    "final_train_accuracy": round(float(hist["accuracy"][-1]), 4),
    "final_val_accuracy": round(float(hist["val_accuracy"][-1]), 4),
    "confusion_matrix": cm.tolist(),
    "artifact": "mnist_cnn.keras",
    "charts": sorted([p.name for p in REPORT_DIR.glob("*.png")]),
}

for out_json in (ARTIFACT_DIR / "dl_metrics.json", REPORT_DIR / "dl_metrics.json"):
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(dl_metrics, f, indent=2)

print("Saved metrics JSON to ml_artifacts/dl_metrics.json and reports/dl/dl_metrics.json")
"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (EduMind AI)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path("/Users/ahmed/Desktop/EduMind-AI/notebooks/03_mnist_cnn.ipynb")
out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote notebook: {out_path} ({len(cells)} cells)")
