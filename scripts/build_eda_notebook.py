"""Build the complete, executable EduMind AI EDA Jupyter Notebook.

Creates notebooks/01_student_performance_eda.ipynb covering Phases 1-6:
  Phase 1: Data understanding
  Phase 2: Data preprocessing
  Phase 3: Statistical analysis
  Phase 4: Required visualizations (8 charts)
  Phase 5: Educational insights (printed data-backed summaries)
  Phase 6: ML preparation (leakage-aware datasets)

Run this script to generate the .ipynb, then execute it with:
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_student_performance_eda.ipynb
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
        """# EduMind AI — Exploratory Data Analysis (UCI Student Performance Dataset)

**Project:** AI-Powered Smart Education Platform (`EduMind AI`) — SMIT Final Examination  
**Dataset:** UCI Machine Learning Repository — Student Performance (Dataset ID: 320)  
**Source:** https://archive.ics.uci.edu/dataset/320/student+performance  
**Primary File:** `data/raw/student-mat.csv` (Mathematics course, semicolon-delimited)

> **Important Note on Integrity:**  
> All outputs, tables, statistics, and charts in this notebook are computed directly from the untouched raw CSV file in `data/raw/`. No attendance percentages or assignment score columns are invented — we analyze only the columns verified to exist in the dataset.
"""
    ),
    code(
        """# Phase 0: Imports and directory setup
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style for clean, publication-ready charts
sns.set_theme(style="whitegrid", palette="deep", font_scale=1.05)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

# Resolve project root reliably whether run from root or notebooks/
cwd = Path.cwd().resolve()
PROJECT_ROOT = cwd.parent if cwd.name == "notebooks" else cwd

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "student-mat.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports" / "eda"
DJANGO_CHARTS_DIR = PROJECT_ROOT / "static" / "charts"

for folder in (PROCESSED_DIR, REPORT_DIR, DJANGO_CHARTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

def save_fig(fig, filename: str):
    \"\"\"Save every chart to both reports/eda/ and static/charts/ (for Django).\"\"\"
    fig.savefig(REPORT_DIR / filename)
    fig.savefig(DJANGO_CHARTS_DIR / filename)

print("Project root:", PROJECT_ROOT)
print("Raw CSV exists:", RAW_PATH.exists())
"""
    ),
    md(
        """## Phase 1: Data Understanding

We load `student-mat.csv` using `sep=";"` because the UCI CSV uses semicolons instead of commas.
We inspect:
- Shape (rows × columns)
- Exact column names and data types
- Sample records
- Numerical vs. categorical columns
- Target variable (`G3`, final grade from 0 to 20)
- Missing values, duplicate rows, and invalid/out-of-range values based on `student.txt`.
"""
    ),
    code(
        """# Load untouched copy of the raw dataset
df_raw = pd.read_csv(RAW_PATH, sep=";")

print(f"Dataset shape: {df_raw.shape[0]} rows x {df_raw.shape[1]} columns")
print("\\nColumns:")
print(list(df_raw.columns))
print("\\nData types:")
print(df_raw.dtypes.value_counts())
print("\\nFirst 5 rows:")
df_raw.head()
"""
    ),
    code(
        """# Detailed schema info & numerical vs categorical split
numerical_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df_raw.select_dtypes(exclude=[np.number]).columns.tolist()

print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")
print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")

print("\\nMissing values per column (total =", int(df_raw.isna().sum().sum()), "):")
print(df_raw.isna().sum()[df_raw.isna().sum() > 0] if df_raw.isna().sum().sum() > 0 else "None — 0 missing values.")

# Check duplicate rows
dup_count = int(df_raw.duplicated().sum())
print(f"\\nExact duplicate rows: {dup_count}")

# Check categorical unique values for consistency
print("\\nUnique values in categorical columns:")
for col in categorical_cols:
    print(f"  {col}: {sorted(df_raw[col].unique().tolist())}")
"""
    ),
    code(
        """# Validate numerical ranges against the official UCI documentation (student.txt)
expected_ranges = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 4),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20),
    "G3": (0, 20),
}

print("Range validation against student.txt:")
range_issues = 0
for col, (lo, hi) in expected_ranges.items():
    actual_min, actual_max = int(df_raw[col].min()), int(df_raw[col].max())
    ok = (actual_min >= lo) and (actual_max <= hi)
    if not ok:
        range_issues += 1
    status = "OK" if ok else "OUT OF RANGE"
    print(f"  {col:12s}: actual [{actual_min:2d}, {actual_max:2d}] | expected [{lo:2d}, {hi:2d}] -> {status}")

print(f"\\nTotal range issues found: {range_issues}")

# Examine G3 target variable specifically (especially zero scores)
zero_g3 = int((df_raw["G3"] == 0).sum())
zero_g2 = int((df_raw["G2"] == 0).sum())
zero_g1 = int((df_raw["G1"] == 0).sum())
print(f"\\nTarget G3 overview:")
print(df_raw["G3"].describe())
print(f"Zero grades count -> G1: {zero_g1}, G2: {zero_g2}, G3: {zero_g3}")
print("Note: G3 = 0 represents valid recorded outcomes (e.g., students who missed/dropped the final exam), so we keep them.")
"""
    ),
    md(
        """## Phase 2: Data Preprocessing

Our preprocessing follows strict integrity rules:
1. Work on a **copy** (`df_clean = df_raw.copy()`) so `data/raw/student-mat.csv` remains untouched.
2. **Missing values:** Verified 0 missing values — no imputation needed.
3. **Duplicates:** Verified 0 exact duplicate rows — no rows removed.
4. **Outliers:** We detect outliers using the **IQR method** (`Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`) and **document** them without deleting valid students (e.g., high `absences` are genuine academic risk signals!).
5. **Derived readable columns (for EDA charts only):**
   - `parent_edu_max`: max of `Medu` and `Fedu`
   - `parent_edu_avg`: average of `Medu` and `Fedu`
   - `passed`: `1` if `G3 >= 10` else `0` (standard Portuguese 0–20 passing threshold)
   - `at_risk`: `1` if `G3 < 10` else `0`
   - `studytime_label`: human-readable labels matching `student.txt`
6. **Encoding:** Produce a cleanly one-hot/binary encoded ML-ready dataset in Phase 6.
"""
    ),
    code(
        """# Keep untouched raw dataframe separate from cleaned dataframe
df_clean = df_raw.copy()

# Defensive strip of whitespace in string columns (if any)
for col in categorical_cols:
    df_clean[col] = df_clean[col].astype(str).str.strip()

# IQR Outlier Detection on key numerical columns
outlier_rows = []
for col in ["age", "studytime", "failures", "absences", "G1", "G2", "G3"]:
    q1 = df_clean[col].quantile(0.25)
    q3 = df_clean[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    n_low = int((df_clean[col] < lower).sum())
    n_high = int((df_clean[col] > upper).sum())
    outlier_rows.append({
        "column": col,
        "Q1": round(float(q1), 2),
        "Q3": round(float(q3), 2),
        "IQR": round(float(iqr), 2),
        "lower_bound": round(float(lower), 2),
        "upper_bound": round(float(upper), 2),
        "n_below": n_low,
        "n_above": n_high,
        "total_outliers": n_low + n_high,
    })

outliers_df = pd.DataFrame(outlier_rows)
print("IQR Outlier Report (valid records retained — NOT dropped):")
display(outliers_df)

# Save cleaned dataset with raw + helpful documented helper columns
edu_labels = {0: "None", 1: "Primary (4th)", 2: "5th-9th grade", 3: "Secondary", 4: "Higher"}
study_labels = {1: "<2 hrs", 2: "2-5 hrs", 3: "5-10 hrs", 4: ">10 hrs"}

df_clean["passed"] = (df_clean["G3"] >= 10).astype(int)
df_clean["at_risk"] = (df_clean["G3"] < 10).astype(int)
df_clean["parent_edu_max"] = df_clean[["Medu", "Fedu"]].max(axis=1)
df_clean["parent_edu_avg"] = df_clean[["Medu", "Fedu"]].mean(axis=1)
df_clean["Medu_label"] = df_clean["Medu"].map(edu_labels)
df_clean["Fedu_label"] = df_clean["Fedu"].map(edu_labels)
df_clean["studytime_label"] = df_clean["studytime"].map(study_labels)

cleaned_path = PROCESSED_DIR / "student_mat_cleaned.csv"
df_clean.to_csv(cleaned_path, index=False)
print(f"Saved cleaned dataset: {cleaned_path} ({df_clean.shape[0]} rows x {df_clean.shape[1]} cols)")
"""
    ),
    md(
        """## Phase 3: Statistical Analysis

We compute exact descriptive statistics (mean, median, standard deviation, min, max, Q1, Q2, Q3, IQR), skewness, and Pearson correlations with `G3` for all original numerical features.
"""
    ),
    code(
        """# Descriptive statistics for original numerical columns
stats = pd.DataFrame({
    "count": df_raw[numerical_cols].count(),
    "mean": df_raw[numerical_cols].mean(),
    "median": df_raw[numerical_cols].median(),
    "std": df_raw[numerical_cols].std(),
    "min": df_raw[numerical_cols].min(),
    "Q1_25%": df_raw[numerical_cols].quantile(0.25),
    "Q2_50%": df_raw[numerical_cols].quantile(0.50),
    "Q3_75%": df_raw[numerical_cols].quantile(0.75),
    "max": df_raw[numerical_cols].max(),
    "skewness": df_raw[numerical_cols].skew(),
}).round(3)

stats.to_csv(REPORT_DIR / "statistical_summary.csv")
print("Descriptive Statistical Summary (all 16 numerical features):")
display(stats)

# Pass / At-Risk breakdown
pass_count = int(df_clean["passed"].sum())
risk_count = int(df_clean["at_risk"].sum())
print(f"\\nPass rate (G3 >= 10): {pass_count}/{len(df_clean)} ({pass_count/len(df_clean)*100:.2f}%)")
print(f"At-risk rate (G3 < 10): {risk_count}/{len(df_clean)} ({risk_count/len(df_clean)*100:.2f}%)")

# Pearson correlation matrix
corr_matrix = df_raw[numerical_cols].corr(method="pearson").round(3)
corr_matrix.to_csv(REPORT_DIR / "correlation_matrix.csv")

g3_corr = corr_matrix["G3"].drop("G3").sort_values(ascending=False)
print("\\nPearson correlation with Final Grade (G3):")
display(g3_corr.to_frame(name="corr_with_G3"))
"""
    ),
    md(
        """## Phase 4: Required Visualizations

All 8 visualizations use **only verified columns** from `student-mat.csv` and are saved to both `reports/eda/` and `static/charts/` (ready for the Django EDA dashboard).
"""
    ),
    code(
        """# 1. Final score (G3) distribution
fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(df_clean["G3"], bins=21, binrange=(-0.5, 20.5), kde=True, color="#2563eb", edgecolor="white", ax=ax)
mean_g3 = df_clean["G3"].mean()
med_g3 = df_clean["G3"].median()
ax.axvline(mean_g3, color="#dc2626", linestyle="--", linewidth=2, label=f"Mean = {mean_g3:.2f}")
ax.axvline(med_g3, color="#16a34a", linestyle="-.", linewidth=2, label=f"Median = {med_g3:.2f}")
ax.axvline(10, color="#6b7280", linestyle=":", linewidth=1.8, label="Pass threshold = 10")
ax.set_title("1. Final Mathematics Grade (G3) Distribution (n = 395)", fontweight="bold")
ax.set_xlabel("Final Grade G3 (0–20)")
ax.set_ylabel("Number of Students")
ax.set_xticks(range(0, 21, 2))
ax.legend()
save_fig(fig, "01_g3_distribution.png")
plt.show()
"""
    ),
    code(
        """# 2. Study time versus examination scores (G3)
order_study = ["<2 hrs", "2-5 hrs", "5-10 hrs", ">10 hrs"]
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=df_clean, x="studytime_label", y="G3", order=order_study, hue="studytime_label", palette="Blues", legend=False, ax=ax)
sns.stripplot(data=df_clean, x="studytime_label", y="G3", order=order_study, color="#1e293b", alpha=0.35, size=3.5, jitter=True, ax=ax)
ax.set_title("2. Weekly Study Time vs Final Grade (G3)", fontweight="bold")
ax.set_xlabel("Weekly Study Time (studytime)")
ax.set_ylabel("Final Grade G3 (0–20)")
save_fig(fig, "02_studytime_vs_g3.png")
plt.show()
"""
    ),
    code(
        """# 3. Absences versus examination scores (G3)
fig, ax = plt.subplots(figsize=(9, 5))
sns.regplot(
    data=df_clean,
    x="absences",
    y="G3",
    scatter_kws={"alpha": 0.55, "s": 35, "color": "#0ea5e9"},
    line_kws={"color": "#dc2626", "linewidth": 2},
    ax=ax,
)
r_abs = df_clean["absences"].corr(df_clean["G3"])
ax.set_title(f"3. School Absences vs Final Grade (G3) (Pearson r = {r_abs:.3f})", fontweight="bold")
ax.set_xlabel("Number of School Absences")
ax.set_ylabel("Final Grade G3 (0–20)")
save_fig(fig, "03_absences_vs_g3.png")
plt.show()
"""
    ),
    code(
        """# 4. Previous grades (G1, G2) versus final grades (G3)
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, col, color in zip(axes, ["G1", "G2"], ["#2563eb", "#7c3aed"]):
    sns.regplot(
        data=df_clean,
        x=col,
        y="G3",
        scatter_kws={"alpha": 0.55, "s": 35, "color": color},
        line_kws={"color": "#dc2626", "linewidth": 2},
        ax=ax,
    )
    r_val = df_clean[col].corr(df_clean["G3"])
    ax.set_title(f"{col} vs Final Grade G3 (r = {r_val:.3f})", fontweight="bold")
    ax.set_xlabel(f"Period Grade {col} (0–20)")
    ax.set_ylabel("Final Grade G3 (0–20)")
fig.suptitle("4. Previous Period Grades vs Final Grade (G3)", fontweight="bold", y=1.02)
save_fig(fig, "04_previous_grades_vs_g3.png")
plt.show()
"""
    ),
    code(
        """# 5. Performance distribution by gender (sex)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=df_clean, x="sex", y="G3", hue="sex", palette={"F": "#ec4899", "M": "#3b82f6"}, legend=False, ax=axes[0])
axes[0].set_title("G3 Boxplot by Sex", fontweight="bold")
axes[0].set_xlabel("Sex (F = Female, M = Male)")
axes[0].set_ylabel("Final Grade G3 (0–20)")

sns.kdeplot(data=df_clean, x="G3", hue="sex", fill=True, common_norm=False, palette={"F": "#ec4899", "M": "#3b82f6"}, alpha=0.35, ax=axes[1])
axes[1].set_title("G3 Density Distribution by Sex", fontweight="bold")
axes[1].set_xlabel("Final Grade G3 (0–20)")
fig.suptitle("5. Academic Performance Distribution by Gender", fontweight="bold", y=1.02)
save_fig(fig, "05_performance_by_gender.png")
plt.show()
"""
    ),
    code(
        """# 6. Performance by parental education (Medu & Fedu)
edu_order = ["None", "Primary (4th)", "5th-9th grade", "Secondary", "Higher"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

sns.boxplot(data=df_clean, x="Medu_label", y="G3", order=edu_order, hue="Medu_label", palette="YlGnBu", legend=False, ax=axes[0])
axes[0].set_title("Mother's Education (Medu) vs G3", fontweight="bold")
axes[0].set_xlabel("Mother's Education Level")
axes[0].set_ylabel("Final Grade G3 (0–20)")
axes[0].tick_params(axis="x", rotation=20)

sns.boxplot(data=df_clean, x="Fedu_label", y="G3", order=edu_order, hue="Fedu_label", palette="PuBuGn", legend=False, ax=axes[1])
axes[1].set_title("Father's Education (Fedu) vs G3", fontweight="bold")
axes[1].set_xlabel("Father's Education Level")
axes[1].tick_params(axis="x", rotation=20)

fig.suptitle("6. Final Grade (G3) by Parental Education Level", fontweight="bold", y=1.02)
save_fig(fig, "06_performance_by_parent_education.png")
plt.show()
"""
    ),
    code(
        """# 7. Correlation heatmap (all numerical features)
fig, ax = plt.subplots(figsize=(13, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    annot_kws={"size": 8},
    ax=ax,
)
ax.set_title("7. Pearson Correlation Heatmap (Numerical Features)", fontweight="bold")
save_fig(fig, "07_correlation_heatmap.png")
plt.show()
"""
    ),
    code(
        """# 8. Boxplots for important numerical variables
important_num = ["age", "studytime", "failures", "absences", "G1", "G2", "G3"]
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
axes = axes.flatten()
for i, col in enumerate(important_num):
    sns.boxplot(y=df_clean[col], color="#60a5fa", ax=axes[i])
    axes[i].set_title(col, fontweight="bold")
    axes[i].set_ylabel("")
axes[-1].axis("off")  # empty 8th subplot slot
fig.suptitle("8. Boxplots of Key Numerical Variables (Outlier Inspection)", fontweight="bold", y=1.02)
plt.tight_layout()
save_fig(fig, "08_numerical_boxplots.png")
plt.show()
"""
    ),
    md(
        """## Phase 5: Educational Insights (Data-Backed Group Summaries)

Remember: **correlation does not imply causation.** Below we compute exact group averages to support written insights in `reports/eda/eda_findings.md`.
"""
    ),
    code(
        """print("=== Mean G3 by Weekly Study Time ===")
print(df_clean.groupby("studytime_label")["G3"].agg(["count", "mean", "median", "std"]).reindex(order_study).round(2))

print("\\n=== Mean G3 by Past Failures ===")
print(df_clean.groupby("failures")["G3"].agg(["count", "mean", "median", "std"]).round(2))

print("\\n=== Mean G3 by Sex ===")
print(df_clean.groupby("sex")["G3"].agg(["count", "mean", "median", "std"]).round(2))

print("\\n=== Mean G3 by Mother's Education (Medu) ===")
print(df_clean.groupby("Medu_label")["G3"].agg(["count", "mean", "median", "std"]).reindex(edu_order).round(2))

print("\\n=== Mean G3 by Father's Education (Fedu) ===")
print(df_clean.groupby("Fedu_label")["G3"].agg(["count", "mean", "median", "std"]).reindex(edu_order).round(2))

print("\\n=== Mean G3 by Higher Education Aspiration (higher) ===")
print(df_clean.groupby("higher")["G3"].agg(["count", "mean", "median", "std"]).round(2))

print("\\n=== Mean G3 by Home Internet Access (internet) ===")
print(df_clean.groupby("internet")["G3"].agg(["count", "mean", "median", "std"]).round(2))

print("\\n=== Mean G3 by Extra School Support (schoolsup) ===")
print(df_clean.groupby("schoolsup")["G3"].agg(["count", "mean", "median", "std"]).round(2))

print("\\n=== Mean G3 by Paid Extra Classes (paid) ===")
print(df_clean.groupby("paid")["G3"].agg(["count", "mean", "median", "std"]).round(2))

print("\\n=== At-Risk Rate by Absence Buckets ===")
abs_bins = pd.cut(df_clean["absences"], bins=[-1, 0, 5, 10, 20, 100], labels=["0", "1-5", "6-10", "11-20", "21+"])
print(df_clean.groupby(abs_bins, observed=False).agg(count=("G3", "count"), mean_G3=("G3", "mean"), at_risk_pct=("at_risk", lambda s: s.mean() * 100)).round(2))
"""
    ),
    md(
        """## Phase 6: ML Preparation (Leakage-Aware Datasets)

To prevent **data leakage**, we NEVER include `G3`, `passed`, or `at_risk` as input features.
We export **two** clean, encoded ML-ready CSVs so our next ML & DL phase can compare realistic scenarios:

1. **`student_mat_ml_with_history.csv`** — includes `G1` and `G2` (valid only when predicting `G3` *after* period 1 and 2 exams are graded).
2. **`student_mat_ml_no_grades.csv`** — excludes `G1` and `G2` (valid for *early-warning* prediction at the start of the semester before any exams occur).

Both files keep the regression target **`G3`** and classification targets **`passed`** (1 if `G3 >= 10`) / **`at_risk`** (1 if `G3 < 10`) clearly separated as target columns at the end.
"""
    ),
    code(
        """# Encode binary and nominal categorical columns cleanly
binary_map = {
    "school": {"GP": 0, "MS": 1},
    "sex": {"F": 0, "M": 1},
    "address": {"R": 0, "U": 1},
    "famsize": {"LE3": 0, "GT3": 1},
    "Pstatus": {"A": 0, "T": 1},
    "schoolsup": {"no": 0, "yes": 1},
    "famsup": {"no": 0, "yes": 1},
    "paid": {"no": 0, "yes": 1},
    "activities": {"no": 0, "yes": 1},
    "nursery": {"no": 0, "yes": 1},
    "higher": {"no": 0, "yes": 1},
    "internet": {"no": 0, "yes": 1},
    "romantic": {"no": 0, "yes": 1},
}

nominal_cols = ["Mjob", "Fjob", "reason", "guardian"]

df_encoded = df_raw.copy()
for col, mapping in binary_map.items():
    df_encoded[col] = df_encoded[col].map(mapping)

df_encoded = pd.get_dummies(df_encoded, columns=nominal_cols, drop_first=False, dtype=int)

# Verify zero missing values and all numeric dtypes
assert df_encoded.isna().sum().sum() == 0, "Unexpected NaN values after encoding!"
assert all(pd.api.types.is_numeric_dtype(df_encoded[c]) for c in df_encoded.columns), "Non-numeric column found!"

# Add targets at the end
targets = pd.DataFrame({
    "G3": df_raw["G3"].astype(int),
    "passed": (df_raw["G3"] >= 10).astype(int),
    "at_risk": (df_raw["G3"] < 10).astype(int),
})

# Dataset A: WITH historical grades G1 & G2
feature_cols_with_hist = [c for c in df_encoded.columns if c != "G3"]
df_ml_with_hist = pd.concat([df_encoded[feature_cols_with_hist], targets], axis=1)

# Dataset B: WITHOUT historical grades G1 & G2 (early-warning)
feature_cols_no_grades = [c for c in df_encoded.columns if c not in ("G1", "G2", "G3")]
df_ml_no_grades = pd.concat([df_encoded[feature_cols_no_grades], targets], axis=1)

path_with_hist = PROCESSED_DIR / "student_mat_ml_with_history.csv"
path_no_grades = PROCESSED_DIR / "student_mat_ml_no_grades.csv"

df_ml_with_hist.to_csv(path_with_hist, index=False)
df_ml_no_grades.to_csv(path_no_grades, index=False)

# Safety check: verify target G3 does not appear in feature lists
assert "G3" not in feature_cols_with_hist
assert "G3" not in feature_cols_no_grades
assert "G1" not in feature_cols_no_grades and "G2" not in feature_cols_no_grades

print(f"Saved {path_with_hist.name}: {df_ml_with_hist.shape} ({len(feature_cols_with_hist)} features + 3 target cols)")
print(f"Saved {path_no_grades.name}: {df_ml_no_grades.shape} ({len(feature_cols_no_grades)} features + 3 target cols)")

# Save machine-readable EDA summary JSON for Django /ai/eda/ integration
eda_summary = {
    "dataset": "UCI Student Performance (student-mat.csv)",
    "source_url": "https://archive.ics.uci.edu/dataset/320/student+performance",
    "rows": int(df_raw.shape[0]),
    "columns": int(df_raw.shape[1]),
    "numerical_count": len(numerical_cols),
    "categorical_count": len(categorical_cols),
    "missing_values": int(df_raw.isna().sum().sum()),
    "duplicate_rows": int(df_raw.duplicated().sum()),
    "g3_mean": round(float(df_raw["G3"].mean()), 2),
    "g3_median": round(float(df_raw["G3"].median()), 2),
    "g3_std": round(float(df_raw["G3"].std()), 2),
    "g3_min": int(df_raw["G3"].min()),
    "g3_max": int(df_raw["G3"].max()),
    "pass_rate_pct": round(float(df_clean["passed"].mean() * 100), 2),
    "at_risk_rate_pct": round(float(df_clean["at_risk"].mean() * 100), 2),
    "zero_g3_count": int((df_raw["G3"] == 0).sum()),
    "top_positive_corr_with_g3": {k: float(v) for k, v in g3_corr.head(5).items()},
    "top_negative_corr_with_g3": {k: float(v) for k, v in g3_corr.tail(5).items()},
    "ml_features_with_history": len(feature_cols_with_hist),
    "ml_features_no_grades": len(feature_cols_no_grades),
    "charts": sorted([p.name for p in REPORT_DIR.glob("*.png")]),
}

with open(REPORT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
    json.dump(eda_summary, f, indent=2)

print("\\nSaved eda_summary.json successfully!")
print(json.dumps(eda_summary, indent=2))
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

out_path = Path("/Users/ahmed/Desktop/EduMind-AI/notebooks/01_student_performance_eda.ipynb")
out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote notebook: {out_path} ({len(cells)} cells)")
