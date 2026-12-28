# EduMind AI — Smart Education Platform

Final examination project for **AI & Data Science (SMIT)**. EduMind AI is a modular monolithic Django web application integrating six required components: Exploratory Data Analysis (EDA), Machine Learning (ML), Deep Learning (DL), Generative AI, Django Web Development, and Agentic AI.

## 1. Problem Statement & Objectives
Students often discover learning gaps only after examinations, while teachers lack a unified way to monitor attendance, grades, and at-risk learners. EduMind AI brings academic records, predictive modeling, AI-assisted revision material, and multi-tool study planning into one role-protected platform.

## 2. System Architecture
```text
Browser (Bootstrap 5 + Chart.js)
        │
Django Views & Role-Based Access Control
  ├── accounts      (Custom User, authentication, RBAC decorators)
  ├── students      (Student dashboard, date-wise attendance, Join a Class)
  ├── teachers      (Teacher dashboard, at-risk monitoring, search)
  ├── academics     (Classes, join codes, enrollment requests, schedules, attendance, records)
  ├── assessments   (Assignments, submissions, quizzes, MCQ management)
  └── ai_services   (EDA, ML pipelines, DL CNN, Generative AI, 5-tool Agentic AI)
        │
SQLite Database  +  Saved Artifacts (ml_artifacts/*.joblib, *.keras)  +  LLM API (Server-Side)
```

## 3. Technology Stack
- **Web Framework:** Django 5.2, Django Templates, Bootstrap 5, Chart.js, SQLite
- **Data Science & EDA:** Python 3.12, pandas, NumPy, Matplotlib, Seaborn, Jupyter
- **Machine Learning:** scikit-learn (`RandomForestRegressor`, `LogisticRegression`, `ColumnTransformer`, `Pipeline`)
- **Deep Learning:** TensorFlow 2.16 / Keras 3.7 (MNIST CNN)
- **Generative AI & Agentic AI:** Groq API (`llama-3.3-70b-versatile`) with server-side credentials and Pydantic JSON validation

## 4. Dataset & Verified Results
- **Tabular Dataset:** UCI Student Performance — Mathematics (`data/raw/student-mat.csv`, 395 rows × 33 columns). Original file kept untouched in `data/raw/`.
  - Source: https://archive.ics.uci.edu/dataset/320/student+performance
  - `G3` mean: `10.42`, median: `11.0`, pass rate (`G3 >= 10`): `67.09%`, at-risk (`G3 < 10`): `32.91%`.
- **ML Models (`notebooks/02_student_performance_ml.ipynb`, 80/20 split, `random_state=42`):**
  - Regression (`G3`): `Random Forest Regressor` — `MAE = 1.1919`, `RMSE = 2.0071`, `R² = 0.8035`
  - Classification (`Low <10`, `Average 10–13`, `High >=14`): `Logistic Regression` — `Low-Perf Recall = 0.9231`, `Accuracy = 0.8481`, `Macro F1 = 0.8481`
- **DL Model (`notebooks/03_mnist_cnn.ipynb`, MNIST 60k/10k):**
  - CNN (`225,034` parameters): `Test Accuracy = 98.92%`, `Test Loss = 0.0306`
- **Agentic AI (`apps/ai_services/agent/`):**
  - 5 student-scoped tools: `get_student_data()`, `predict_performance()`, `identify_weak_topics()`, `generate_study_plan()`, `recommend_resources()`.
  - Uses native LLM tool calling when configured; falls back transparently to a structured 5-tool workflow offline.

## 5. User Roles & Security
- **Student:** Views own grades, date-wise attendance, today's class schedule, assignments, quizzes, study plans, and requests class enrollment via joining code or accepts/declines teacher invitations.
- **Teacher:** Manages only their own classes, unique joining codes (copy/regenerate/deactivate), pending join requests, exact-username invitations, class schedules, today-only Odoo-style roll-call attendance, records, assignments, and quizzes. **Cannot browse the full platform student directory.**
- **Admin:** Retains Django admin privileges.
- All secrets remain in `.env` (git-ignored). Safe placeholders are in `.env.example`.

## 6. Installation & Execution
```bash

> **Note on Installation & Python Version:**
> This project requires **Python 3.10 – 3.12**. Using **Python 3.13+** will cause `pip install` to hang or fail while building dependencies from source (`pyproject.toml`), as TensorFlow 2.16 and NumPy 1.x do not provide pre-built wheels for newer Python versions.
>
> For a fast setup, ensure you are using Python 3.11 or 3.12

# 1. Clone the repo in a new folder
git clone https://github.com/Farhanharoon116/Edumind

# 2. Install dependencies (if setting up fresh)
pip install -r requirements.txt

# 3. Configure environment variables (optional for live LLM calls)
cp .env.example .env
# Add your GROQ_API_KEY inside .env

# 4. Run database migrations & seed demo data
python manage.py migrate
python seed_demo_data.py

# 5. Start the development server
python manage.py runserver
```

Open `http://127.0.0.1:8000/`.

## 7. Demo Credentials
| Role | Username | Password |
| :--- | :--- | :--- |
| Teacher | `teacher_demo` | `EduMind123!` |
| Student (On Track) | `ali_student` | `EduMind123!` |
| Student (At Risk) | `sara_student` | `EduMind123!` |

## 8. Testing & Verification
```bash
python manage.py check
python scripts/test_ml_service.py
python scripts/test_dl_service.py
python scripts/test_genai_service.py
python scripts/test_django_app.py
python scripts/test_enrollment_security.py
python scripts/demo_agent.py
```

## 9. Limitations & Future Improvements
- ML models were trained on 395 records from two Portuguese secondary schools; predictions are statistical estimates and should support, not replace, teacher judgment.
- Topic-level weakness analysis requires quiz/question-tag data beyond subject-level totals.
- Future work: topic-tagged quizzes, PostgreSQL deployment, and automated scheduled backups.

## 10. References
- P. Cortez & A. Silva (2008). *Using Data Mining to Predict Secondary School Student Performance.* UCI Machine Learning Repository (Dataset ID: 320).
- LeCun et al. *MNIST Database of Handwritten Digits.*
- Django, scikit-learn, TensorFlow/Keras, and pandas official documentation.
