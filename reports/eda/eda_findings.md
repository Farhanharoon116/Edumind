# EduMind AI — Verified EDA Findings Report

**Dataset:** UCI Student Performance — Mathematics (`data/raw/student-mat.csv`)  
**Source:** https://archive.ics.uci.edu/dataset/320/student+performance  
**Executed Notebook:** `notebooks/01_student_performance_eda.ipynb`  
**Statistical Tables:** `reports/eda/statistical_summary.csv`, `reports/eda/correlation_matrix.csv`, `reports/eda/eda_summary.json`

---

## 1. Data Quality & Understanding Summary
- **Shape:** `395` student records × `33` columns (`16` numerical `int64`, `17` categorical `str`).
- **Missing values:** `0` across all 33 columns (no imputation needed).
- **Duplicate rows:** `0` exact duplicates (no rows removed).
- **Range validation against `student.txt`:** `0` out-of-range values across all 16 numerical features.
- **Target variable (`G3`, 0–20 scale):**
  - Mean: **`10.42`** | Median: **`11.0`** | Std Dev: **`4.58`**
  - Min: **`0`** | Q1 (25%): **`8.0`** | Q3 (75%): **`14.0`** | Max: **`20`**
  - Skewness: **`-0.733`** (left-skewed due to `38` zero grades)
  - Pass rate (`G3 >= 10`): **`265 / 395` (`67.09%`)**
  - At-risk rate (`G3 < 10`): **`130 / 395` (`32.91%`)**
  - Zero scores: `G1` has `0`, `G2` has `13`, and `G3` has `38` (valid recorded outcomes retained in the dataset).
- **Unavailable columns note:** This dataset does **not** include attendance percentage or assignment scores; only `absences`, `studytime`, `failures`, and period grades (`G1`, `G2`, `G3`) are present.

## 2. Key Statistical Relationships (Pearson Correlation with `G3`)
| Rank | Feature | Correlation (`r`) | Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `G2` | **`+0.905`** | Very strong positive linear association with final grade |
| 2 | `G1` | **`+0.801`** | Strong positive linear association with final grade |
| 3 | `Medu` | **`+0.217`** | Weak-to-moderate positive association (mother's education) |
| 4 | `Fedu` | **`+0.152`** | Weak positive association (father's education) |
| 5 | `studytime` | **`+0.098`** | Small positive association |
| 6 | `absences` | **`+0.034`** | Near-zero linear correlation overall (see non-linear note below) |
| — | `failures` | **`-0.360`** | Moderate negative association (strongest non-grade risk signal) |
| — | `age` | **`-0.162`** | Weak negative association (older students in class often repeated grades) |
| — | `goout` | **`-0.133`** | Weak negative association (going out with friends) |
| — | `traveltime` | **`-0.117`** | Weak negative association |

## 3. Educational Insights (Correlation ≠ Causation)

> **Important:** All findings below describe **statistical associations** observed in this sample of 395 Portuguese secondary school math students. They do **not** prove direct cause-and-effect relationships.

### Factors Associated with Higher Performance
- **Strong historical grades (`G1`, `G2`):** Students who perform well in Periods 1 and 2 almost always finish strongly (`r = 0.801` and `r = 0.905`).
- **Higher education aspirations (`higher = yes`):** Mean `G3 = 10.61` (`n = 375`) vs `6.80` (`n = 20`) for students not planning higher education.
- **Parental education (`Medu`, `Fedu`):** Students whose mothers have higher education average **`11.76`** (`n = 131`) vs **`8.68`** (`n = 59`) for primary education. (Note: `Medu = None` has only `n = 3` students and `Fedu = None` has only `n = 2`, too small to generalize.)
- **Weekly study time (`studytime`):** Students studying `5–10 hrs` average **`11.40`** (median `12.0`) and `>10 hrs` average **`11.26`** (median `12.0`), compared to **`10.05`** (median `10.0`) for `<2 hrs`.
- **Paid extra classes (`paid = yes`):** Mean `G3 = 10.92` (`n = 181`) vs `9.99` (`n = 214`) without paid classes.
- **Home internet (`internet = yes`):** Mean `G3 = 10.62` (`n = 329`) vs `9.41` (`n = 66`).
- **Sex differences:** Male students averaged **`10.91`** (`n = 187`, median `11.0`) vs female students **`9.97`** (`n = 208`, median `10.0`).

### Factors Associated with Lower Performance & Academic Risk Indicators
- **Past class failures (`failures`):** The clearest early-warning risk factor:
  - `0` failures (`n = 312`): mean `G3 = 11.25`
  - `1` failure (`n = 50`): mean `G3 = 8.12`
  - `2` failures (`n = 17`): mean `G3 = 6.24`
  - `3` failures (`n = 16`): mean `G3 = 5.69`
- **High absences (`11+` days) — non-linear pattern:**
  - `0` absences (`n = 115`): mean `G3 = 8.44`, at-risk **`43.48%`** — this unusual spike occurs because `G3 = 0` records (students who likely stopped attending or missed the final exam) are concentrated in the zero-absence bucket.
  - Among students with recorded absences: `1–5` days → **`21.64%`** at-risk, `6–10` days → **`26.25%`**, `11–20` days → **`43.14%`**, `21+` days → **`53.33%`** at-risk.
- **Extra school support (`schoolsup = yes`):** Mean `G3 = 9.43` (`n = 51`) vs `10.56` (`n = 344`). This does **not** mean extra support harms grades — it is a classic example of **confounding / reverse selection** (students who are already struggling are the ones enrolled in extra school support).

## 4. ML Preparation & Data Leakage Safeguards
Two clean, numeric, zero-NaN datasets were generated in `data/processed/`:
1. **`student_mat_ml_with_history.csv`** (`395 × 48` — `45` features + `3` targets: `G3`, `passed`, `at_risk`): includes `G1` and `G2`. Appropriate for **mid-semester** grade prediction.
2. **`student_mat_ml_no_grades.csv`** (`395 × 46` — `43` features + `3` targets: `G3`, `passed`, `at_risk`): excludes `G1` and `G2`. Appropriate for **early-warning** risk detection at the start of the term.

**Leakage checks verified:**
- `G3`, `passed`, and `at_risk` are excluded from all feature columns.
- `G1` and `G2` are excluded from the early-warning dataset.
- Binary columns mapped to `0/1`; nominal columns (`Mjob`, `Fjob`, `reason`, `guardian`) one-hot encoded.

## 5. Generated Visualizations (in `reports/eda/` and `static/charts/`)
1. `01_g3_distribution.png` — Final grade (`G3`) histogram + KDE + mean/median/pass lines
2. `02_studytime_vs_g3.png` — Weekly study time boxplot + jittered strip plot
3. `03_absences_vs_g3.png` — Absences vs `G3` scatter with regression line
4. `04_previous_grades_vs_g3.png` — `G1` and `G2` vs `G3` side-by-side regression plots
5. `05_performance_by_gender.png` — `G3` boxplot and KDE density by `sex`
6. `06_performance_by_parent_education.png` — `G3` by `Medu` and `Fedu`
7. `07_correlation_heatmap.png` — Triangular Pearson correlation heatmap (all 16 numeric columns)
8. `08_numerical_boxplots.png` — Outlier inspection boxplots for 7 key numerical features
