"""Reusable Machine Learning Prediction Service for EduMind AI.

Pure Python service layer — contains zero Django view/HTTP dependencies.
Designed to be called directly from Django views or Agentic AI tools.

Public functions:
    - predict_student_score(student_data: dict) -> dict
    - classify_student_performance(student_data: dict) -> dict
    - get_model_metrics() -> dict
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

# Heavy ML libraries (joblib, numpy, pandas) are imported lazily inside functions
# so Django startup and non-ML pages (login, dashboards, attendance) stay instant.

# Resolve project root cleanly: apps/ai_services/ml/predictor.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_DIR = PROJECT_ROOT / "ml_artifacts"
METRICS_PATH = ARTIFACT_DIR / "ml_metrics.json"
REG_MODEL_PATH = ARTIFACT_DIR / "regression_pipeline.joblib"
CLS_MODEL_PATH = ARTIFACT_DIR / "classification_pipeline.joblib"


class InputValidationError(ValueError):
    """Raised when incoming student data fails schema validation."""


@lru_cache(maxsize=1)
def _load_metrics_raw() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"ML metrics file not found at {METRICS_PATH}. Run the ML training notebook first."
        )
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _load_regression_pipeline():
    if not REG_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Regression model not found at {REG_MODEL_PATH}. Run the ML training notebook first."
        )
    import joblib

    return joblib.load(REG_MODEL_PATH)


@lru_cache(maxsize=1)
def _load_classification_pipeline():
    if not CLS_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Classification model not found at {CLS_MODEL_PATH}. Run the ML training notebook first."
        )
    import joblib

    return joblib.load(CLS_MODEL_PATH)


def _score_to_band(score: float) -> str:
    if score < 10:
        return "Low Performance"
    if score <= 13:
        return "Average Performance"
    return "High Performance"


def _validate_and_prepare(student_data: dict[str, Any]):
    """Validate student_data against ml_metrics.json feature_schema and return 1-row DataFrame."""
    import math
    import pandas as pd

    if not isinstance(student_data, dict):
        raise InputValidationError("student_data must be a dictionary of feature name -> value.")

    metrics = _load_metrics_raw()
    feature_cols = metrics["feature_columns"]
    schema = metrics["feature_schema"]
    num_schema = schema["numerical"]
    cat_schema = schema["categorical"]

    # Reject target leakage if someone accidentally passes G3? Warn by ignoring cleanly
    missing = [col for col in feature_cols if col not in student_data]
    if missing:
        raise InputValidationError(f"Missing required feature(s): {', '.join(missing)}")

    cleaned_row: dict[str, Any] = {}
    errors: list[str] = []

    for col in feature_cols:
        val = student_data[col]
        if col in num_schema:
            try:
                fval = float(val)
                if math.isnan(fval) or math.isinf(fval):
                    raise ValueError("NaN/Inf")
            except (TypeError, ValueError):
                errors.append(f"'{col}' must be a valid number (got {val!r}).")
                continue

            lo = num_schema[col]["min"]
            hi = num_schema[col]["max"]
            # Allow slightly wider range for G1/G2 (0-20 scale) and absences (0-93)
            if col in ("G1", "G2"):
                lo, hi = 0.0, 20.0
            elif col == "absences":
                lo, hi = 0.0, 93.0
            if fval < lo or fval > hi:
                errors.append(f"'{col}'={fval} is out of valid range [{lo}, {hi}].")
                continue
            cleaned_row[col] = fval
        elif col in cat_schema:
            sval = str(val).strip()
            allowed = cat_schema[col]["allowed"]
            if sval not in allowed:
                errors.append(f"'{col}'={sval!r} is invalid; allowed values: {allowed}.")
                continue
            cleaned_row[col] = sval

    if errors:
        raise InputValidationError("Invalid input data: " + " | ".join(errors))

    return pd.DataFrame([cleaned_row], columns=feature_cols)


def predict_student_score(student_data: dict[str, Any]) -> dict[str, Any]:
    """Predict a student's expected final Mathematics grade (G3, 0-20 scale).

    Returns a structured dict with ``ok: True`` on success or ``ok: False`` on error.
    """
    try:
        X_one = _validate_and_prepare(student_data)
        pipe = _load_regression_pipeline()
        metrics = _load_metrics_raw()

        raw_pred = float(pipe.predict(X_one)[0])
        clipped_pred = round(max(0.0, min(raw_pred, 20.0)), 2)

        return {
            "ok": True,
            "model_type": "regression",
            "model_name": metrics["regression"]["selected_model"],
            "predicted_score": clipped_pred,
            "raw_predicted_score": round(raw_pred, 2),
            "scale": "0-20",
            "predicted_band": _score_to_band(clipped_pred),
            "note": (
                "Predicted score is a statistical estimate based on historical student data, "
                "not a guaranteed final examination outcome."
            ),
        }
    except (InputValidationError, FileNotFoundError) as exc:
        return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {"ok": False, "error": f"Prediction failed: {exc}", "error_type": type(exc).__name__}


def classify_student_performance(student_data: dict[str, Any]) -> dict[str, Any]:
    """Classify a student into Low, Average, or High Performance.

    Returns predicted class, class probabilities (when supported), and low-performance risk flag.
    """
    try:
        X_one = _validate_and_prepare(student_data)
        pipe = _load_classification_pipeline()
        metrics = _load_metrics_raw()

        pred_class = str(pipe.predict(X_one)[0])
        probabilities: dict[str, float] = {}
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(X_one)[0]
            classes = [str(c) for c in pipe.classes_]
            probabilities = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}

        low_prob = probabilities.get("Low Performance", 1.0 if pred_class == "Low Performance" else 0.0)

        return {
            "ok": True,
            "model_type": "classification",
            "model_name": metrics["classification"]["selected_model"],
            "predicted_class": pred_class,
            "probabilities": probabilities,
            "low_performance_probability": round(float(low_prob), 4),
            "is_at_risk": pred_class == "Low Performance" or low_prob >= 0.50,
            "thresholds": metrics["classification_thresholds"],
            "note": (
                "Classification reflects statistical similarity to past student outcomes "
                "and should support — not replace — teacher judgment."
            ),
        }
    except (InputValidationError, FileNotFoundError) as exc:
        return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {"ok": False, "error": f"Classification failed: {exc}", "error_type": type(exc).__name__}


def get_model_metrics() -> dict[str, Any]:
    """Return evaluation metrics, selected models, thresholds, and feature schema."""
    try:
        data = _load_metrics_raw()
        return {"ok": True, **data}
    except FileNotFoundError as exc:
        return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
