"""Smoke-test EduMind AI's reusable ML prediction service against real test records."""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from apps.ai_services.ml.predictor import (
    predict_student_score,
    classify_student_performance,
    get_model_metrics,
)


def main():
    metrics = get_model_metrics()
    assert metrics["ok"] is True, f"get_model_metrics failed: {metrics}"
    print("=== get_model_metrics() OK ===")
    print("  Selected Regressor :", metrics["regression"]["selected_model"])
    print("  Selected Classifier:", metrics["classification"]["selected_model"])
    print("  Confusion Matrix   :", metrics["classification"]["confusion_matrix"])

    samples_path = PROJECT_ROOT / "reports" / "ml" / "sample_test_records.csv"
    df_samples = pd.read_csv(samples_path)

    print("\n=== Testing 5 Real Held-Out Test Records ===")
    for idx, row in df_samples.iterrows():
        actual_g3 = row["actual_G3"]
        actual_cls = row["actual_class"]
        features = row.drop(labels=["actual_G3", "actual_class"]).to_dict()

        reg_res = predict_student_score(features)
        cls_res = classify_student_performance(features)
        assert reg_res["ok"] is True, f"Row {idx} regression failed: {reg_res}"
        assert cls_res["ok"] is True, f"Row {idx} classification failed: {cls_res}"

        print(
            f"  Test #{idx+1}: Actual G3={actual_g3:4.1f} ({actual_cls:19s}) | "
            f"Pred G3={reg_res['predicted_score']:5.2f} | "
            f"Pred Class={cls_res['predicted_class']:19s} (low_prob={cls_res['low_performance_probability']:.3f})"
        )

    print("\n=== Testing Invalid Input Handling ===")
    # 1. Missing feature
    bad_missing = df_samples.iloc[0].drop(labels=["actual_G3", "actual_class", "G1"]).to_dict()
    r1 = predict_student_score(bad_missing)
    assert r1["ok"] is False and "Missing required feature" in r1["error"], r1
    print("  Missing feature handled OK ->", r1["error"])

    # 2. Out-of-range numeric
    bad_range = df_samples.iloc[0].drop(labels=["actual_G3", "actual_class"]).to_dict()
    bad_range["G1"] = 25
    r2 = predict_student_score(bad_range)
    assert r2["ok"] is False and "out of valid range" in r2["error"], r2
    print("  Out-of-range G1 handled OK ->", r2["error"])

    # 3. Invalid categorical
    bad_cat = df_samples.iloc[0].drop(labels=["actual_G3", "actual_class"]).to_dict()
    bad_cat["sex"] = "X"
    r3 = classify_student_performance(bad_cat)
    assert r3["ok"] is False and "invalid" in r3["error"], r3
    print("  Invalid category handled OK ->", r3["error"])

    # 4. Wrong input type
    r4 = predict_student_score("not a dict")  # type: ignore[arg-type]
    assert r4["ok"] is False, r4
    print("  Non-dict input handled OK ->", r4["error"])

    print("\nALL ML SERVICE TESTS PASSED!")


if __name__ == "__main__":
    main()
