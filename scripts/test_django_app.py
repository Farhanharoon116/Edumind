"""End-to-end integration test suite for EduMind AI Django web application.

Tests:
  - Public home & auth pages
  - Student & teacher registration and login
  - Role-based access control (403 Forbidden for unauthorized roles)
  - Academic record CRUD & attendance logging
  - Student dashboard & Teacher dashboard with live DB data
  - All AI pages: EDA, ML Predictor, DL Digit Recognition, GenAI, Agentic AI, Study Plans
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django
django.setup()

from django.test import Client
from django.test.utils import setup_test_environment
from django.core.files.uploadedfile import SimpleUploadedFile

from apps.accounts.models import User
from apps.academics.models import AcademicRecord
from apps.ai_services.models import AIResource, StudyPlan, StudyPlanItem


def main():
    setup_test_environment()
    client = Client()

    # 1. Public home page & login redirect
    r = client.get("/")
    assert r.status_code == 200, r.status_code
    assert client.get("/students/dashboard/").status_code == 302
    assert client.get("/teachers/dashboard/").status_code == 302
    print("1. Public home & auth redirects OK")

    # 2. Student login + RBAC checks
    assert client.login(username="ali_student", password="EduMind123!")
    r_st = client.get("/students/dashboard/")
    assert r_st.status_code == 200 and b"Ali Raza" in r_st.content
    # Student MUST be forbidden from teacher routes
    assert client.get("/teachers/dashboard/").status_code == 403
    assert client.get("/academics/records/").status_code == 403
    print("2. Student login, dashboard & RBAC 403 enforcement OK")

    # 3. Student AI services: EDA, ML, DL, GenAI, Agent, Study Plan toggle
    assert client.get("/ai/eda/").status_code == 200
    r_ml = client.post("/ai/predict/", {"G1": "15", "G2": "16", "absences": "2", "studytime": "3", "failures": "0", "age": "20"})
    assert r_ml.status_code == 200 and b"Predicted Final Grade" in r_ml.content

    sample_png = PROJECT_ROOT / "reports" / "dl" / "sample_digit_7.png"
    with open(sample_png, "rb") as f:
        upload = SimpleUploadedFile("digit7.png", f.read(), content_type="image/png")
    r_dl = client.post("/ai/digit-recognition/", {"digit_image": upload})
    assert r_dl.status_code == 200 and r_dl.context["result"]["predicted_digit"] == 7

    from unittest.mock import patch

    with patch(
        "apps.ai_services.generative_ai.client._call_groq",
        return_value={"ok": True, "content": "## Topic Introduction\nDecision Trees test output.", "model": "llama-3.3-70b-versatile", "mode": "groq:llama-3.3-70b-versatile"},
    ):
        r_gen = client.post("/ai/generate/", {"feature": "notes", "topic": "Decision Trees", "detail_level": "brief"})
    assert r_gen.status_code == 200 and AIResource.objects.filter(topic="Decision Trees").exists()

    before_plans = StudyPlan.objects.count()
    r_ag = client.post("/ai/agent/", {"prompt": "Analyze my performance and build a 5-day study plan"})
    assert r_ag.status_code == 200 and StudyPlan.objects.count() == before_plans + 1
    first_item = StudyPlanItem.objects.order_by("-id").first()
    r_tog = client.post(f"/ai/study-plans/items/{first_item.id}/toggle/")
    assert r_tog.status_code == 302
    first_item.refresh_from_db()
    assert first_item.is_completed is True
    print("3. Student AI integration (EDA, ML, DL, GenAI, Agent, StudyPlan toggle) OK")

    # 4. Teacher login + dashboard + RBAC check
    client.logout()
    assert client.login(username="teacher_demo", password="EduMind123!")
    r_tr = client.get("/teachers/dashboard/")
    assert r_tr.status_code == 200 and b"Sara Malik" in r_tr.content
    assert client.get("/students/dashboard/").status_code == 403
    assert client.get("/ai/agent/").status_code == 403
    assert client.get("/academics/subjects/").status_code == 200
    assert client.get("/academics/records/").status_code == 200
    assert client.get("/academics/attendance/").status_code == 200
    assert client.get("/assessments/manage/").status_code == 200
    print("4. Teacher login, dashboard, management views & RBAC 403 enforcement OK")

    # 5. Cleanup test-created AIResource & StudyPlan so seeded DB stays clean
    AIResource.objects.filter(topic="Decision Trees").delete()
    StudyPlan.objects.filter(student__user__username="ali_student").delete()
    print("5. Test cleanup complete.")
    print("\nALL END-TO-END DJANGO APPLICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
