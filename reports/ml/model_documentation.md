# EduMind AI — Machine Learning Model Documentation

**Dataset:** UCI Student Performance — Mathematics (`data/raw/student-mat.csv`, `395` rows × `33` columns)  
**Target:** `G3` (Final Mathematics Grade, `0–20` scale)  
**Train/Test Split:** `80%` train (`316` samples) / `20%` test (`79` samples), `random_state = 42`  
**Notebook:** `notebooks/02_student_performance_ml.ipynb`  
**Service Layer:** `apps/ai_services/ml/predictor.py`

---

## 1. Preprocessing Pipeline & Leakage Prevention
- Each model wraps a fresh `ColumnTransformer` inside a scikit-learn `Pipeline`:
  - **Numerical features (`15`):** `StandardScaler()`
  - **Categorical features (`17`):** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- `train_test_split` runs **before** `.fit()`, so scaling statistics and category encodings are learned strictly from training data (zero data leakage).
- **`G3` is strictly excluded from input features `X`.**
- Historical period grades (`G1`, `G2`) are included for mid-semester `G3` prediction. (For start-of-semester prediction before exams exist, `data/processed/student_mat_ml_no_grades.csv` is available separately.)

---

## 2. Model 1: Academic Performance Regression (`G3`)

**Selection Criterion:** Lowest RMSE on the held-out test set (`n = 79`).

| Model | MAE | MSE | RMSE | R² (Test) | 5-Fold CV R² (Train) | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** (`n_estimators=200`, `max_depth=8`) | **1.1919** | **4.0283** | **2.0071** | **0.8035** | **0.9015** | **Yes** |
| Linear Regression | 1.6467 | 5.6566 | 2.3784 | 0.7241 | 0.8263 | No |
| Decision Tree Regressor (`max_depth=5`) | 1.4622 | 7.0367 | 2.6527 | 0.6568 | 0.8208 | No |

- **Saved Artifact:** `ml_artifacts/regression_pipeline.joblib`

---

## 3. Model 2: Student Performance Classification (3 Classes)

**Grading-Scale Thresholds (0–20 Portuguese scale):**
- **`Low Performance`:** `G3 < 10` (below standard pass mark)
- **`Average Performance`:** `10 <= G3 <= 13` (pass / satisfactory)
- **`High Performance`:** `G3 >= 14` (good / excellent)

**Split:** Stratified 80/20 split (`stratify=y_cls`, `random_state=42`). All candidates use `class_weight="balanced"`.  
**Selection Criterion:** Highest **Low-Performance Recall** (catching struggling students early), tie-broken by Macro F1-score.

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | Low-Perf Recall | Low-Perf F1 | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`max_iter=1000`) | 0.8481 | 0.8459 | 0.8537 | 0.8481 | **0.9231** | **0.9412** | **Yes** |
| Random Forest Classifier (`n_estimators=200`, `max_depth=8`) | 0.8608 | 0.8607 | 0.8742 | 0.8660 | 0.8846 | 0.8679 | No |
| Decision Tree Classifier (`max_depth=5`) | 0.8228 | 0.8270 | 0.8319 | 0.8283 | 0.8077 | 0.8400 | No |

**Why Logistic Regression was selected:** Even though Random Forest achieved 1.27% higher overall accuracy (`0.8608` vs `0.8481`), Logistic Regression caught **24 of 26** actual low-performing students (**`92.31%` recall**, `0.9412` F1) and **never** misclassified a Low-Performance student as High Performance.

**Confusion Matrix — Logistic Regression (rows = actual, cols = predicted):**

| Actual \ Predicted | Low (`G3 < 10`) | Average (`10–13`) | High (`14–20`) |
| :--- | :---: | :---: | :---: |
| **Low (`G3 < 10`)** | **24** | 2 | 0 |
| **Average (`10–13`)** | 1 | **26** | 6 |
| **High (`14–20`)** | 0 | 3 | **17** |

- **Saved Artifact:** `ml_artifacts/classification_pipeline.joblib`

---

## 4. Django Integration (`apps/ai_services/ml/predictor.py`)

```python
from apps.ai_services.ml.predictor import (
    predict_student_score,
    classify_student_performance,
    get_model_metrics,
)

# 1. Regression prediction (returns dict with ok, predicted_score, predicted_band, note)
reg_result = predict_student_score(student_data)

# 2. Classification prediction (returns dict with ok, predicted_class, probabilities, is_at_risk)
cls_result = classify_student_performance(student_data)

# 3. Model metadata, evaluation tables, and feature validation schema
metrics = get_model_metrics()
```

All three functions:
- Load saved `.joblib` pipelines once lazily (`@lru_cache(maxsize=1)`).
- Validate required keys, numerical types/ranges, and allowed categorical values.
- Return structured dictionaries with `ok: False` and clear error messages on invalid input.

---

## 5. Limitations & Responsible Use
- **Predictions are NOT guarantees:** Scores and classes are statistical estimates learned from 395 Portuguese secondary school math students (2008). They should **support**, not replace, teacher judgment.
- **Dependence on `G1` and `G2`:** High predictive performance strongly relies on historical period grades. If a new student has no prior exam grades, accuracy drops significantly.
- **Small sample size & generalizability:** Results from 395 students in two schools may not generalize directly to other subjects, countries, or university courses without retraining.
- **Zero-grade edge case:** Students with `G3 = 0` (38 records) represent missed/incomplete exams, creating larger regression residuals near the bottom of the scale.

---

## 6. Generated Files
- `notebooks/02_student_performance_ml.ipynb` (executed, with inline outputs & charts)
- `ml_artifacts/regression_pipeline.joblib`
- `ml_artifacts/classification_pipeline.joblib`
- `ml_artifacts/ml_metrics.json`
- `reports/ml/regression_results.csv`, `reports/ml/classification_results.csv`, `reports/ml/sample_test_records.csv`
- Visualizations (saved in `reports/ml/` and mirrored in `static/charts/ml_*.png`):
  - `01_regression_comparison.png`
  - `02_regression_actual_vs_predicted.png`
  - `03_classification_comparison.png`
  - `04_classification_confusion_matrix.png`
