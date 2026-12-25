"""Reusable Deep Learning Handwritten Digit Recognition Service for EduMind AI.

Pure Python service layer — contains zero Django view/HTTP dependencies.
Accepts a file path, bytes, file-like object (e.g. Django UploadedFile), or PIL Image.

Public functions:
    - predict_handwritten_digit(image) -> dict
    - get_dl_metrics() -> dict
"""

from __future__ import annotations

from functools import lru_cache
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_DIR = PROJECT_ROOT / "ml_artifacts"
MODEL_PATH = ARTIFACT_DIR / "mnist_cnn.keras"
METRICS_PATH = ARTIFACT_DIR / "dl_metrics.json"

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, extension, or size validation."""


@lru_cache(maxsize=1)
def _load_cnn_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained CNN model not found at {MODEL_PATH}. Run notebooks/03_mnist_cnn.ipynb first."
        )
    # Import TensorFlow lazily so Django startup stays fast
    from tensorflow import keras

    return keras.models.load_model(MODEL_PATH)


@lru_cache(maxsize=1)
def get_dl_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        return {"ok": False, "error": f"DL metrics not found at {METRICS_PATH}."}
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return {"ok": True, **json.load(f)}


def _open_and_validate_image(image: Any) -> Image.Image:
    """Validate uploaded image type/size and return a PIL Image object."""
    if isinstance(image, Image.Image):
        return image.copy()

    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            raise ImageValidationError(f"Image file not found: {path}")
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ImageValidationError(
                f"Unsupported file type '{path.suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
            )
        if path.stat().st_size > MAX_FILE_SIZE_BYTES:
            raise ImageValidationError("Image file exceeds the 5 MB limit.")
        with open(path, "rb") as f:
            raw_bytes = f.read()
    elif isinstance(image, (bytes, bytearray)):
        if len(image) > MAX_FILE_SIZE_BYTES:
            raise ImageValidationError("Image file exceeds the 5 MB limit.")
        raw_bytes = bytes(image)
    elif hasattr(image, "read"):
        # Django UploadedFile or standard file-like object
        name = getattr(image, "name", None)
        if name:
            ext = Path(name).suffix.lower()
            if ext and ext not in ALLOWED_EXTENSIONS:
                raise ImageValidationError(
                    f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
                )
        size = getattr(image, "size", None)
        if size is not None and size > MAX_FILE_SIZE_BYTES:
            raise ImageValidationError("Image file exceeds the 5 MB limit.")
        raw_bytes = image.read()
        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            raise ImageValidationError("Image file exceeds the 5 MB limit.")
    else:
        raise ImageValidationError(
            "Unsupported image input. Provide a file path, bytes, uploaded file, or PIL Image."
        )

    if not raw_bytes:
        raise ImageValidationError("Uploaded image file is empty.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.load()
        return pil_img
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc


def preprocess_for_mnist(pil_img: Image.Image) -> tuple[np.ndarray, bool]:
    """Convert any digit image to MNIST-compatible shape (1, 28, 28, 1), float32 in [0, 1].

    If the image has a bright background (e.g. black ink on white paper), we automatically
    invert it so it matches MNIST's white-digit-on-black-background convention.
    """
    # Convert transparent PNGs onto a white background before grayscale conversion
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil_img = Image.alpha_composite(bg, rgba)

    gray = pil_img.convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    # Detect white/bright background (mean border/overall brightness > 127)
    inverted = False
    if float(arr.mean()) > 127.0:
        gray = ImageOps.invert(gray)
        inverted = True

    # Resize to 28x28 consistently using high-quality resampling
    gray_28 = gray.resize((28, 28), Image.Resampling.LANCZOS)
    arr_28 = np.asarray(gray_28, dtype=np.float32) / 255.0

    # Reshape to (batch=1, height=28, width=28, channels=1)
    tensor = arr_28.reshape(1, 28, 28, 1)
    return tensor, inverted


def predict_handwritten_digit(image: Any) -> dict[str, Any]:
    """Predict handwritten digit (0-9) from an uploaded image using the saved MNIST CNN."""
    try:
        pil_img = _open_and_validate_image(image)
        x_input, was_inverted = preprocess_for_mnist(pil_img)
        model = _load_cnn_model()

        probs = model.predict(x_input, verbose=0)[0]
        predicted_digit = int(np.argmax(probs))
        confidence = float(probs[predicted_digit])

        top_3_idx = np.argsort(probs)[::-1][:3]
        top_3 = [
            {"digit": int(i), "confidence": round(float(probs[i]) * 100, 2)}
            for i in top_3_idx
        ]

        return {
            "ok": True,
            "model_name": "edumind_mnist_cnn",
            "predicted_digit": predicted_digit,
            "confidence": round(confidence * 100, 2),
            "confidence_raw": round(confidence, 4),
            "top_3": top_3,
            "all_probabilities": {str(i): round(float(probs[i]) * 100, 2) for i in range(10)},
            "auto_inverted": was_inverted,
            "preprocessed_shape": list(x_input.shape),
        }
    except (ImageValidationError, FileNotFoundError) as exc:
        return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"Digit prediction failed: {exc}", "error_type": type(exc).__name__}
