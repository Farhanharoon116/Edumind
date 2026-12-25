# EduMind AI — Smart Education Platform

Final examination project for **AI & Data Science (SMIT)** — a modular monolithic Django web application integrating **all six mandatory components**:

| Component | Implementation | Key Artifacts / URL |
| :--- | :--- | :--- |
| **1. EDA** | UCI Student Performance (`student-mat.csv`, 395 × 33) | `notebooks/01_student_performance_eda.ipynb`, `/ai/eda/` |
| **2. Machine Learning** | Random Forest Regressor (`R²=0.8035`) + Logistic Regression (`Low-Perf Recall=0.9231`) | `notebooks/02_student_performance_ml.ipynb`, `ml_artifacts/*.joblib`, `/ai/predict/` |
| **3. Deep Learning** | MNIST Keras CNN (`Test Accuracy=98.92%`, `225,034` params) | `notebooks/03_mnist_cnn.ipynb`, `ml_artifacts/mnist_cnn.keras`, `/ai/digit-recognition/` |
| **4. Generative AI** | 5 features powered by **Groq LLM API** (`llama-3.3-70b-versatile`): notes, JSON-validated MCQs, explainer, summarizer, Q&A | `apps/ai_services/generative_ai/client.py`, `/ai/generate/` |
| **5. Django Web App** | Modular monolith (`accounts`, `students`, `teachers`, `academics`, `assessments`, `ai_services`) + Bootstrap 5 + Chart.js | `/students/dashboard/`, `/teachers/dashboard/` |
| **6. Agentic AI** | Pure-Python multi-step tool-calling agent with DB trace + persisted study roadmaps | `apps/ai_services/agent/`, `/ai/agent/`, `/ai/study-plans/` |

## Setup & Run (Local)

```bash
# 1. Activate the Python 3.12 virtual environment
source .venv/bin/activate

# 2. Configure Groq LLM API key (https://console.groq.com/keys)
cp .env.example .env
# Edit .env and set GROQ_API_KEY=<your-groq-key>

# 3. Apply database migrations and seed demo data
python manage.py migrate
python scripts/seed_demo_data.py

# 4. Run the development server
python manage.py runserver
```

Open `http://127.0.0.1:8000/`.

## Demo Accounts

| Role | Username | Password | Notes |
| :--- | :--- | :--- | :--- |
| **Teacher** | `teacher_demo` | `EduMind123!` | Manages 3 subjects, records, attendance & assignments |
| **Student (On Track)** | `ali_student` | `EduMind123!` | Good grades & attendance |
| **Student (At Risk)** | `sara_student` | `EduMind123!` | Lower scores & higher absences (flagged on teacher dashboard) |

## Verification Scripts

```bash
python scripts/test_ml_service.py      # ML regression/classification + validation
python scripts/test_dl_service.py      # DL CNN + image preprocessing + upload view
python scripts/test_django_app.py      # Full web app + RBAC + all AI integrations
```

## Notes
- `data/raw/` holds the untouched original UCI CSV files.
- If `LLM_API_KEY` is blank in `.env`, Generative AI clearly reports `local-fallback` mode and never fails during offline demos.
- Predictions are statistical estimates and should support — not replace — teacher judgment.
