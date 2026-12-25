# Dataset README — UCI Student Performance Dataset (EduMind AI)

## Source & Citation
- **Name:** Student Performance Dataset (ID: 320)
- **Source:** UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/320/student+performance
- **Original Authors:** P. Cortez and A. Silva (2008), *Using Data Mining to Predict Secondary School Student Performance*, FUBUTEC 2008.
- **Files in `data/raw/` (Untouched Originals):**
  - `student-mat.csv` — Mathematics course (`395` rows, `33` columns, semicolon-delimited `;`). **Primary dataset used for EduMind AI EDA, ML, and DL.**
  - `student-por.csv` — Portuguese language course (`649` rows, `33` columns, semicolon-delimited `;`).
  - `student.txt` — Official attribute documentation.
  - `student-merge.R` — Official R script noting 382 students appear in both files.

> **Do not edit or overwrite files inside `data/raw/`.** All preprocessing writes to `data/processed/`.

## Column Reference (Verified from `student.txt` and CSV Header)

### School & Demographic Attributes
| Column | Type | Allowed Values | Description |
| :--- | :--- | :--- | :--- |
| `school` | binary | `GP`, `MS` | Student's school (`GP` = Gabriel Pereira, `MS` = Mousinho da Silveira) |
| `sex` | binary | `F`, `M` | Student's sex |
| `age` | numeric | 15–22 | Student's age |
| `address` | binary | `U`, `R` | Urban (`U`) or Rural (`R`) home address |
| `famsize` | binary | `LE3`, `GT3` | Family size (`<= 3` or `> 3`) |
| `Pstatus` | binary | `T`, `A` | Parents' cohabitation status (`T` = together, `A` = apart) |
| `Medu` | ordinal | 0–4 | Mother's education (`0`=none, `1`=primary 4th, `2`=5th–9th, `3`=secondary, `4`=higher) |
| `Fedu` | ordinal | 0–4 | Father's education (same scale as `Medu`) |
| `Mjob`, `Fjob` | nominal | `teacher`, `health`, `services`, `at_home`, `other` | Mother's / Father's occupation |
| `reason` | nominal | `home`, `reputation`, `course`, `other` | Reason to choose this school |
| `guardian` | nominal | `mother`, `father`, `other` | Student's guardian |

### Study Habits, Support & Lifestyle
| Column | Type | Allowed Values | Description |
| :--- | :--- | :--- | :--- |
| `traveltime` | ordinal | 1–4 | Home to school travel time (`1`: <15 min … `4`: >1 hr) |
| `studytime` | ordinal | 1–4 | Weekly study time (`1`: <2 hrs, `2`: 2–5 hrs, `3`: 5–10 hrs, `4`: >10 hrs) |
| `failures` | numeric | 0–4 | Number of past class failures (`n` if `1 <= n < 3`, else `4`) |
| `schoolsup`, `famsup`, `paid` | binary | `yes`, `no` | Extra school support, family support, paid extra classes |
| `activities`, `nursery`, `higher`, `internet`, `romantic` | binary | `yes`, `no` | Extracurriculars, nursery, higher ed goal, home internet, romantic relationship |
| `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health` | ordinal | 1–5 | Family relationship, free time, going out, workday/weekend alcohol, health |
| `absences` | numeric | 0–93 | Number of school absences |

### Course Grades (Target & Period Grades)
| Column | Type | Allowed Values | Description |
| :--- | :--- | :--- | :--- |
| `G1` | numeric | 0–20 | First period grade |
| `G2` | numeric | 0–20 | Second period grade |
| `G3` | numeric | 0–20 | **Final grade (Target variable)** |

## Processed Files (`data/processed/`)
| File | Purpose | Target Columns | Leakage Notes |
| :--- | :--- | :--- | :--- |
| `student_mat_cleaned.csv` | EDA copy with readable labels (`studytime_label`, `Medu_label`, `Fedu_label`, `parent_edu_max`, `parent_edu_avg`, `passed`, `at_risk`) | `G3`, `passed`, `at_risk` | For analysis/visualization only |
| `student_mat_ml_with_history.csv` | Encoded ML/DL dataset **including `G1` & `G2`** | `G3`, `passed`, `at_risk` | Use ONLY when period 1 & 2 grades are known before predicting `G3` |
| `student_mat_ml_no_grades.csv` | Encoded early-warning ML/DL dataset **excluding `G1` & `G2`** | `G3`, `passed`, `at_risk` | Use for start-of-semester risk prediction |

## Important Data Notes
- **Unavailable columns:** This dataset does **not** contain percentage attendance or individual assignment scores; only total `absences` and period grades (`G1`, `G2`, `G3`) are recorded.
- **Data leakage rule:** Never pass `G3`, `passed`, or `at_risk` as input features when training models. When evaluating early-warning models, also exclude `G1` and `G2`.
- **Zero grades:** `G3 = 0` values are valid recorded outcomes (not missing values) and are retained.
- **Statistical summaries:** See `reports/eda/statistical_summary.csv`, `reports/eda/correlation_matrix.csv`, `reports/eda/eda_summary.json`, and `reports/eda/eda_findings.md`.
