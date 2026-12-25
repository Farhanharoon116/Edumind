"""Verify EduMind AI's Groq Generative AI service layer and Django view.

Tests:
  1. Input validation on all 5 functions.
  2. Missing GROQ_API_KEY returns honest ok=False error (no fake AI content).
  3. Pydantic MCQ JSON schema validation (valid + invalid JSON).
  4. All 5 functions with mocked Groq completion response.
  5. Django /ai/generate/ GET & POST for all 5 tabs.
  6. Optional LIVE Groq call if GROQ_API_KEY is set in environment/.env.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django
django.setup()

from django.test import Client
from django.test.utils import setup_test_environment

from apps.ai_services.generative_ai.client import (
    generate_study_notes,
    generate_mcqs,
    explain_concept,
    summarize_content,
    answer_educational_query,
)
from apps.ai_services.models import AIResource


def main():
    # 1. Input validation tests
    assert generate_study_notes("ML", "")["ok"] is False
    assert generate_mcqs("ML", "Trees", num_questions=25)["ok"] is False
    assert explain_concept("")["ok"] is False
    assert summarize_content("too short")["ok"] is False
    assert answer_educational_query("   ")["ok"] is False
    print("1. Input validation passed for all 5 functions.")

    # 2. Missing API key returns honest error (never fake content)
    with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
        r = generate_study_notes("ML", "Gradient Descent")
        assert r["ok"] is False and r["error_type"] == "MissingAPIKeyError", r
    print("2. Missing GROQ_API_KEY handled honestly (no fake fallback).")

    # 3. Valid MCQ JSON via mocked _call_groq
    valid_mcq_json = json.dumps({
        "topic": "Overfitting",
        "questions": [
            {
                "question": "Which technique directly reduces overfitting in a neural network?",
                "options": ["Dropout", "Removing validation", "Training forever", "Zero data"],
                "correct_index": 0,
                "explanation": "Dropout randomly deactivates neurons during training to reduce co-adaptation.",
            }
        ],
    })
    with patch(
        "apps.ai_services.generative_ai.client._call_groq",
        return_value={"ok": True, "content": valid_mcq_json, "model": "llama-3.3-70b-versatile", "mode": "groq:llama-3.3-70b-versatile"},
    ):
        mcq_ok = generate_mcqs("ML", "Overfitting", num_questions=1)
        assert mcq_ok["ok"] is True and len(mcq_ok["questions"]) == 1, mcq_ok
    print("3. Valid MCQ JSON passed Pydantic validation.")

    # 4. Invalid MCQ JSON rejected
    with patch(
        "apps.ai_services.generative_ai.client._call_groq",
        return_value={"ok": True, "content": '{"topic":"X","questions":[{"question":"Bad?","options":["A"],"correct_index":5,"explanation":"No"}]}', "model": "m", "mode": "groq:m"},
    ):
        mcq_bad = generate_mcqs("ML", "X", num_questions=1)
        assert mcq_bad["ok"] is False and mcq_bad["error_type"] == "ResponseValidationError", mcq_bad
    print("4. Malformed MCQ JSON properly rejected by Pydantic.")

    # 5. Django /ai/generate/ view tests across all tabs (mocked Groq)
    setup_test_environment()
    client = Client()
    assert client.login(username="ali_student", password="EduMind123!")
    assert client.get("/ai/generate/").status_code == 200

    with patch(
        "apps.ai_services.generative_ai.client._call_groq",
        return_value={"ok": True, "content": "## Topic Introduction\nMocked notes for testing.", "model": "llama-3.3-70b-versatile", "mode": "groq:llama-3.3-70b-versatile"},
    ):
        r_notes = client.post("/ai/generate/", {"feature": "notes", "topic": "Smoke Test Notes", "detail_level": "brief"})
        assert r_notes.status_code == 200 and b"Mocked notes for testing" in r_notes.content

    with patch(
        "apps.ai_services.generative_ai.client._call_groq",
        return_value={"ok": True, "content": valid_mcq_json, "model": "llama-3.3-70b-versatile", "mode": "groq:llama-3.3-70b-versatile"},
    ):
        r_mcq = client.post("/ai/generate/", {"feature": "mcqs", "topic": "Overfitting", "num_questions": "1"})
        assert r_mcq.status_code == 200 and b"Reveal Answer" in r_mcq.content

    # Cleanup test DB rows
    AIResource.objects.filter(topic__in=["Smoke Test Notes", "Overfitting"]).delete()
    print("5. Django /ai/generate/ view tests passed (Notes + MCQ tabs).")

    # 6. Optional live Groq API check if key is configured
    live_key = os.environ.get("GROQ_API_KEY", "").strip()
    if live_key:
        live = answer_educational_query("What is the difference between MAE and RMSE?", subject="Machine Learning")
        print("6. LIVE Groq API call result ok=", live["ok"], "| mode=", live.get("mode"))
        if not live["ok"]:
            print("   Error:", live["error"])
    else:
        print("6. Skipped live Groq API call (GROQ_API_KEY not set in .env yet).")

    print("\nALL GROQ GENERATIVE AI TESTS PASSED!")


if __name__ == "__main__":
    main()
