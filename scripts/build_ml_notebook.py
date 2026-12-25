"""Build the complete, executable EduMind AI Machine Learning Notebook.

Creates notebooks/02_student_performance_ml.ipynb covering:
  - Leakage-free preprocessing Pipeline (ColumnTransformer inside train/test split)
  - Model 1: Regression (LinearRegression, DecisionTreeRegressor, RandomForestRegressor)
  - Model 2: 3-Class Classification (Low / Average / High Performance from G3)
  - Evaluation tables, confusion matrix, actual-vs-predicted & comparison charts
  - Saving production pipelines (.joblib) + metrics JSON

Run:
  .venv/bin/python scripts/build_ml_notebook.py
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/02_student_performance_ml.ipynb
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
        """# EduMind AI — Machine Learning Training & Evaluation

**Project:** AI-Powered Smart Education Platform (`EduMind AI`) — SMIT Final Examination  
**Dataset:** UCI Student Performance — Mathematics (`data/raw/student-mat.csv`, 395 rows × 33 columns)  
**Target (`G3`):** Final Mathematics Grade (`0–20` scale)

### Key Design Decisions
1. **Zero Data Leakage:** We split the raw dataset *before* fitting `StandardScaler` or `OneHotEncoder`. Both live inside a scikit-learn `Pipeline` (`ColumnTransformer`) trained strictly on the training set.
2. **Historical Grades (`G1`, `G2`):** Included as input features for mid-semester prediction of `G3` (valid only when period 1 & 2 grades are available). `G3` is **never** included in `X`.
3. **Fair Comparison:** All candidate models share the exact same reproducible split (`random_state=42`).
4. **3-Class Performance Thresholds (0–20 Portuguese grading scale):**
   - `Low Performance`: `G3 < 10` (below standard pass mark)
   - `Average Performance`: `10 <= G3 <= 13` (pass / satisfactory)
   - `High Performance`: `G3 >= 14` (good / excellent)
"""
    ),
    code(
        """from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

sns.set_theme(style="whitegrid", palette="deep", font_scale=1.02)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

RANDOM_STATE = 42
cwd = Path.cwd().resolve()
PROJECT_ROOT = cwd.parent if cwd.name == "notebooks" else cwd

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "student-mat.csv"
ARTIFACT_DIR = PROJECT_ROOT / "ml_artifacts"
REPORT_DIR = PROJECT_ROOT / "reports" / "ml"
CHARTS_DIR = PROJECT_ROOT / "static" / "charts"

for d in (ARTIFACT_DIR, REPORT_DIR, CHARTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

def save_fig(fig, filename: str):
    fig.savefig(REPORT_DIR / filename)
    fig.savefig(CHARTS_DIR / f"ml_{filename}")

print("Project root:", PROJECT_ROOT)
print("Raw CSV exists:", RAW_PATH.exists())
"""
    ),
    md(
        """## 1. Load Data & Define Features / Targets

We load the untouched `student-mat.csv` (`sep=";"`) so the scikit-learn `Pipeline` accepts raw student dictionaries directly from Django (no manual pre-encoding needed at inference time).
"""
    ),
    code(
        """df = pd.read_csv(RAW_PATH, sep=";")
assert df.isna().sum().sum() == 0, "Unexpected missing values!"

TARGET_REG = "G3"
FEATURE_COLS = [c for c in df.columns if c != TARGET_REG]

X = df[FEATURE_COLS].copy()
y_reg = df[TARGET_REG].astype(float)

# Create transparent 3-class target from G3
def g3_to_class(g3: float) -> str:
    if g3 < 10:
        return "Low Performance"
    elif g3 <= 13:
        return "Average Performance"
    else:
        return "High Performance"

CLASS_ORDER = ["Low Performance", "Average Performance", "High Performance"]
y_cls = df[TARGET_REG].apply(g3_to_class)

# Identify numerical and categorical feature columns
numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

# Safety assertions against target leakage
assert "G3" not in FEATURE_COLS
print(f"Samples: {len(df)} | Features: {len(FEATURE_COLS)} ({len(numerical_features)} numeric, {len(categorical_features)} categorical)")
print("\\nClassification target distribution:")
print(y_cls.value_counts().reindex(CLASS_ORDER))
print("\\nClassification target percentages:")
print((y_cls.value_counts(normalize=True).reindex(CLASS_ORDER) * 100).round(2))
"""
    ),
    code(
        """# Reusable factory so every model gets a fresh, leak-free ColumnTransformer
def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ],
        remainder="drop",
    )

# Split data cleanly before any fitting
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.20, random_state=RANDOM_STATE
)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_cls, test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls
)

print(f"Regression split  -> train: {len(X_train_r)}, test: {len(X_test_r)}")
print(f"Classifier split  -> train: {len(X_train_c)}, test: {len(X_test_c)} (stratified)")
"""
    ),
    md(
        """## 2. MODEL 1: Academic Performance Regression (`G3`)

We train and compare three candidate regressors on the exact same 80/20 split:
- `Linear Regression`
- `Decision Tree Regressor` (`max_depth=5`)
- `Random Forest Regressor` (`n_estimators=200`, `max_depth=8`)

Evaluation metrics: **MAE, MSE, RMSE, R²** (test set) plus **5-fold CV R²** (training set).
"""
    ),
    code(
        """reg_candidates = {
    "Linear Regression": LinearRegression(),
    "Decision Tree Regressor": DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE),
}

reg_results = []
reg_pipelines = {}
reg_predictions = {}

for name, estimator in reg_candidates.items():
    pipe = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", estimator),
    ])
    pipe.fit(X_train_r, y_train_r)
    y_pred = pipe.predict(X_test_r)

    mae = mean_absolute_error(y_test_r, y_pred)
    mse = mean_squared_error(y_test_r, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test_r, y_pred)
    cv_r2 = cross_val_score(pipe, X_train_r, y_train_r, cv=5, scoring="r2").mean()

    reg_pipelines[name] = pipe
    reg_predictions[name] = y_pred
    reg_results.append({
        "model": name,
        "MAE": round(float(mae), 4),
        "MSE": round(float(mse), 4),
        "RMSE": round(rmse, 4),
        "R2": round(float(r2), 4),
        "CV_R2_mean": round(float(cv_r2), 4),
    })

reg_df = pd.DataFrame(reg_results).sort_values(by=["RMSE", "R2"], ascending=[True, False]).reset_index(drop=True)
display(reg_df)

best_reg_name = reg_df.loc[0, "model"]
best_reg_pipe = reg_pipelines[best_reg_name]
print(f"\\nSelected Regression Model (lowest RMSE): {best_reg_name}")

# Save full regression pipeline (preprocessor + estimator)
reg_artifact_path = ARTIFACT_DIR / "regression_pipeline.joblib"
joblib.dump(best_reg_pipe, reg_artifact_path)
print("Saved:", reg_artifact_path)
"""
    ),
    code(
        """# Visualization 1: Regression Model Comparison (RMSE & R2)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.barplot(data=reg_df, x="model", y="RMSE", hue="model", palette="Blues_d", legend=False, ax=axes[0])
axes[0].set_title("Regression RMSE (Lower is Better)", fontweight="bold")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=15)
for i, v in enumerate(reg_df["RMSE"]):
    axes[0].text(i, v + 0.05, f"{v:.3f}", ha="center", fontsize=9)

sns.barplot(data=reg_df, x="model", y="R2", hue="model", palette="Greens_d", legend=False, ax=axes[1])
axes[1].set_title("Regression R² Score (Higher is Better)", fontweight="bold")
axes[1].set_xlabel("")
axes[1].set_ylim(0, 1.0)
axes[1].tick_params(axis="x", rotation=15)
for i, v in enumerate(reg_df["R2"]):
    axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)

fig.suptitle("Model 1: Regression Candidate Comparison (Test Set, n = 79)", fontweight="bold", y=1.03)
plt.tight_layout()
save_fig(fig, "01_regression_comparison.png")
plt.show()
"""
    ),
    code(
        """# Visualization 2: Actual vs Predicted G3 for Selected Regression Model
y_best_pred = np.clip(reg_predictions[best_reg_name], 0, 20)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

axes[0].scatter(y_test_r, y_best_pred, alpha=0.7, color="#2563eb", edgecolors="white", s=55)
axes[0].plot([0, 20], [0, 20], "r--", linewidth=2, label="Perfect prediction (y = x)")
axes[0].set_title(f"Actual vs Predicted G3 — {best_reg_name}", fontweight="bold")
axes[0].set_xlabel("Actual G3 (0–20)")
axes[0].set_ylabel("Predicted G3 (0–20)")
axes[0].set_xlim(-0.5, 20.5)
axes[0].set_ylim(-0.5, 20.5)
axes[0].legend()

residuals = y_test_r - y_best_pred
axes[1].scatter(y_best_pred, residuals, alpha=0.7, color="#7c3aed", edgecolors="white", s=55)
axes[1].axhline(0, color="#dc2626", linestyle="--", linewidth=2)
axes[1].set_title("Residuals vs Predicted G3", fontweight="bold")
axes[1].set_xlabel("Predicted G3")
axes[1].set_ylabel("Residual (Actual − Predicted)")

plt.tight_layout()
save_fig(fig, "02_regression_actual_vs_predicted.png")
plt.show()
"""
    ),
    md(
        """## 3. MODEL 2: Student Performance Classification (3 Classes)

We train and compare three classifiers using `class_weight="balanced"` to improve sensitivity on smaller classes and **Low Performance** students:
- `Decision Tree Classifier` (`max_depth=5`)
- `Random Forest Classifier` (`n_estimators=200`, `max_depth=8`)
- `Logistic Regression` (`max_iter=1000`)

Selection criterion: **highest Low-Performance Recall**, breaking ties by **highest Macro F1-score**.
"""
    ),
    code(
        """cls_candidates = {
    "Decision Tree Classifier": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest Classifier": RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
}

cls_results = []
cls_pipelines = {}
cls_predictions = {}
cls_reports = {}

for name, estimator in cls_candidates.items():
    pipe = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", estimator),
    ])
    pipe.fit(X_train_c, y_train_c)
    y_pred = pipe.predict(X_test_c)

    acc = accuracy_score(y_test_c, y_pred)
    prec_macro = precision_score(y_test_c, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test_c, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test_c, y_pred, average="macro", zero_division=0)

    report_dict = classification_report(y_test_c, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0)
    low_recall = report_dict["Low Performance"]["recall"]
    low_f1 = report_dict["Low Performance"]["f1-score"]

    cls_pipelines[name] = pipe
    cls_predictions[name] = y_pred
    cls_reports[name] = report_dict
    cls_results.append({
        "model": name,
        "Accuracy": round(float(acc), 4),
        "Precision_macro": round(float(prec_macro), 4),
        "Recall_macro": round(float(rec_macro), 4),
        "F1_macro": round(float(f1_macro), 4),
        "Low_Perf_Recall": round(float(low_recall), 4),
        "Low_Perf_F1": round(float(low_f1), 4),
    })

cls_df = pd.DataFrame(cls_results).sort_values(
    by=["Low_Perf_Recall", "F1_macro"], ascending=[False, False]
).reset_index(drop=True)
display(cls_df)

best_cls_name = cls_df.loc[0, "model"]
best_cls_pipe = cls_pipelines[best_cls_name]
best_cls_pred = cls_predictions[best_cls_name]
print(f"\\nSelected Classification Model (prioritizing Low-Perf Recall, then Macro F1): {best_cls_name}")
print("\\nDetailed Classification Report (Selected Model):")
print(classification_report(y_test_c, best_cls_pred, labels=CLASS_ORDER, zero_division=0))

# Save full classification pipeline (preprocessor + estimator)
cls_artifact_path = ARTIFACT_DIR / "classification_pipeline.joblib"
joblib.dump(best_cls_pipe, cls_artifact_path)
print("Saved:", cls_artifact_path)
"""
    ),
    code(
        """# Visualization 3: Classification Model Comparison
cls_plot = cls_df.melt(
    id_vars="model",
    value_vars=["Accuracy", "F1_macro", "Low_Perf_Recall"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10.5, 4.8))
sns.barplot(data=cls_plot, x="model", y="Score", hue="Metric", palette="Set2", ax=ax)
ax.set_title("Model 2: Classification Candidate Comparison (Test Set, n = 79)", fontweight="bold")
ax.set_xlabel("")
ax.set_ylim(0, 1.05)
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8.5)
ax.legend(title="Metric", loc="lower right")
plt.tight_layout()
save_fig(fig, "03_classification_comparison.png")
plt.show()
"""
    ),
    code(
        """# Visualization 4: Confusion Matrix for Selected Classifier
cm = confusion_matrix(y_test_c, best_cls_pred, labels=CLASS_ORDER)
short_labels = ["Low\\n(G3 < 10)", "Average\\n(10–13)", "High\\n(14–20)"]

fig, ax = plt.subplots(figsize=(6.8, 5.4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=short_labels,
    yticklabels=short_labels,
    cbar=False,
    annot_kws={"size": 14, "weight": "bold"},
    ax=ax,
)
ax.set_title(f"Confusion Matrix — {best_cls_name}", fontweight="bold")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
plt.tight_layout()
save_fig(fig, "04_classification_confusion_matrix.png")
plt.show()
"""
    ),
    md(
        """## 4. Save Evaluation Metrics & Feature Schema for Django

We export `ml_artifacts/ml_metrics.json` containing:
- Exact evaluation metrics for all regression and classification candidates
- Selected model names and selection criteria
- Feature column names, numeric bounds, and allowed categorical values for input validation inside `apps/ai_services/ml/predictor.py`
"""
    ),
    code(
        """# Build feature validation schema straight from verified dataset
feature_schema = {
    "numerical": {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "default": float(df[col].median()),
        }
        for col in numerical_features
    },
    "categorical": {
        col: {
            "allowed": sorted(df[col].unique().tolist()),
            "default": str(df[col].mode().iloc[0]),
        }
        for col in categorical_features
    },
}

metrics_payload = {
    "dataset": "UCI Student Performance (student-mat.csv)",
    "total_samples": int(len(df)),
    "train_samples": int(len(X_train_r)),
    "test_samples": int(len(X_test_r)),
    "random_state": RANDOM_STATE,
    "target": TARGET_REG,
    "classification_thresholds": {
        "Low Performance": "G3 < 10",
        "Average Performance": "10 <= G3 <= 13",
        "High Performance": "G3 >= 14",
    },
    "regression": {
        "selected_model": best_reg_name,
        "selection_criterion": "Lowest RMSE on held-out 20% test set",
        "artifact": "regression_pipeline.joblib",
        "results": reg_results,
    },
    "classification": {
        "selected_model": best_cls_name,
        "selection_criterion": "Highest Low-Performance Recall, tie-broken by Macro F1",
        "artifact": "classification_pipeline.joblib",
        "class_order": CLASS_ORDER,
        "results": cls_results,
        "selected_model_report": cls_reports[best_cls_name],
        "confusion_matrix": cm.tolist(),
    },
    "feature_columns": FEATURE_COLS,
    "feature_schema": feature_schema,
    "charts": sorted([p.name for p in REPORT_DIR.glob("*.png")]),
}

metrics_path = ARTIFACT_DIR / "ml_metrics.json"
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, indent=2)

# Mirror metrics summary into reports/ml/
with open(REPORT_DIR / "ml_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, indent=2)

reg_df.to_csv(REPORT_DIR / "regression_results.csv", index=False)
cls_df.to_csv(REPORT_DIR / "classification_results.csv", index=False)

# Save sample test records (without G3) for Django service verification
sample_tests = X_test_r.head(5).copy()
sample_tests["actual_G3"] = y_test_r.head(5).values
sample_tests["actual_class"] = sample_tests["actual_G3"].apply(g3_to_class)
sample_tests.to_csv(REPORT_DIR / "sample_test_records.csv", index=False)

print("Saved metrics JSON:", metrics_path)
print("Saved CSV tables & sample test records in:", REPORT_DIR)
print("\\nSummary:")
print(f"  Best Regressor : {best_reg_name} -> RMSE={reg_df.loc[0, 'RMSE']}, MAE={reg_df.loc[0, 'MAE']}, R2={reg_df.loc[0, 'R2']}")
print(f"  Best Classifier: {best_cls_name} -> Acc={cls_df.loc[0, 'Accuracy']}, Macro F1={cls_df.loc[0, 'F1_macro']}, Low-Perf Recall={cls_df.loc[0, 'Low_Perf_Recall']}")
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

out_path = Path("/Users/ahmed/Desktop/EduMind-AI/notebooks/02_student_performance_ml.ipynb")
out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote notebook: {out_path} ({len(cells)} cells)")
