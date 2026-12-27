"""Groq-powered Generative AI Service Layer for EduMind AI.

Pure Python service module — contains zero Django view/HTTP dependencies.
Reads credentials strictly from environment variables (never hardcoded):
    - GROQ_API_KEY
    - GROQ_MODEL (default: llama-3.3-70b-versatile)
    - GROQ_TIMEOUT_SECONDS (default: 25)

No hardcoded fake AI responses are returned: if GROQ_API_KEY is missing or the
API fails, every function returns a structured error dict ``{"ok": False, ...}``.

Public functions:
    - generate_study_notes(...)
    - generate_mcqs(...)
    - explain_concept(...)
    - summarize_content(...)
    - answer_educational_query(...)
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator

# Ensure .env is loaded even when called from standalone scripts
load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_TIMEOUT = 25.0
MAX_TEXT_INPUT_CHARS = 12000


class MCQItem(BaseModel):
    question: str = Field(min_length=5)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    explanation: str = Field(min_length=5)

    @field_validator("options")
    @classmethod
    def check_non_empty_options(cls, opts: list[str]) -> list[str]:
        cleaned = [str(o).strip() for o in opts]
        if any(not o for o in cleaned):
            raise ValueError("All 4 MCQ options must be non-empty.")
        return cleaned


class MCQSet(BaseModel):
    topic: str
    questions: list[MCQItem] = Field(min_length=1, max_length=10)


def _get_groq_config() -> tuple[str, str, float]:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    try:
        timeout = float(os.environ.get("GROQ_TIMEOUT_SECONDS", DEFAULT_TIMEOUT))
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    return api_key, model, max(5.0, min(timeout, 60.0))


def _format_student_context(student_context: dict[str, Any] | None) -> str:
    """Include ONLY the minimum non-sensitive educational context needed."""
    if not student_context:
        return ""
    parts = []
    if student_context.get("semester"):
        parts.append(f"Semester: {student_context['semester']}")
    if student_context.get("weak_subject"):
        parts.append(f"Needs extra clarity in: {student_context['weak_subject']}")
    if student_context.get("learning_preference"):
        parts.append(f"Learning preference: {student_context['learning_preference']}")
    if not parts:
        return ""
    return "\nStudent context (personalize gently without exposing metadata): " + "; ".join(parts)


def _to_plain_text(text: str) -> str:
    """Strip Markdown symbols so responses always read as clean plain human text."""
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    text = text.replace("**", "").replace("*", "").replace("`", "")
    return text.strip()


def _call_groq(
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.35,
    json_mode: bool = False,
) -> dict[str, Any]:
    """Execute a validated chat completion request against the Groq API."""
    api_key, model, timeout = _get_groq_config()
    if not api_key:
        return {
            "ok": False,
            "error": "The AI Learning Assistant is currently unavailable. Please try again later.",
            "error_type": "MissingAPIKeyError",
        }

    try:
        from groq import (
            Groq,
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            RateLimitError,
        )
    except ImportError:
        return {
            "ok": False,
            "error": "The 'groq' package is not installed. Run: uv pip install groq",
            "error_type": "ImportError",
        }

    client = Groq(api_key=api_key, timeout=timeout, max_retries=1)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        completion = client.chat.completions.create(**kwargs)
        content = (completion.choices[0].message.content or "").strip()
        if not content:
            return {
                "ok": False,
                "error": "The AI Learning Assistant returned an empty response. Please try again.",
                "error_type": "EmptyResponseError",
            }
        if not json_mode:
            content = _to_plain_text(content)
        usage = getattr(completion, "usage", None)
        return {
            "ok": True,
            "content": content,
            "model": model,
            "mode": "ai-assistant",
            "total_tokens": getattr(usage, "total_tokens", None),
        }
    except RateLimitError:
        return {
            "ok": False,
            "error": "The AI service is busy right now. Please wait a moment and try again.",
            "error_type": "RateLimitError",
        }
    except APITimeoutError:
        return {
            "ok": False,
            "error": "The request timed out. Please try again with a shorter prompt.",
            "error_type": "TimeoutError",
        }
    except APIConnectionError:
        return {
            "ok": False,
            "error": "Unable to reach the AI service. Please check your connection and try again.",
            "error_type": "ConnectionError",
        }
    except APIStatusError:
        return {
            "ok": False,
            "error": "The AI service encountered an error. Please try again later.",
            "error_type": "APIStatusError",
        }
    except Exception as exc:  # pragma: no cover
        return {
            "ok": False,
            "error": "An unexpected error occurred while processing your request.",
            "error_type": type(exc).__name__,
        }


def generate_study_notes(
    subject: str,
    topic: str,
    academic_level: str = "undergraduate",
    detail_level: str = "standard",
    student_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate structured, revision-ready study notes for a topic."""
    subject = (subject or "").strip()
    topic = (topic or "").strip()
    if not topic:
        return {"ok": False, "error": "Topic is required.", "error_type": "ValidationError"}

    system = (
        "You are EduMind AI, a clear, accurate university tutor. Never fabricate citations or formulas. "
        "Write in clean plain human-readable text ONLY. Do NOT use markdown symbols such as *, **, #, ##, or backticks. "
        "Use these exact numbered headings:\n"
        "1. Topic Introduction\n2. Important Concepts\n3. Key Definitions\n4. Examples\n5. Key Takeaways"
    )
    user = (
        f"Subject: {subject or 'General'}\n"
        f"Topic: {topic}\n"
        f"Academic Level: {academic_level}\n"
        f"Detail Level: {detail_level}"
        f"{_format_student_context(student_context)}\n\n"
        "Generate well-structured plain-text study notes following the required numbered headings."
    )
    max_tok = 700 if detail_level == "brief" else 1600 if detail_level == "comprehensive" else 1200
    res = _call_groq(system, user, max_tokens=max_tok, temperature=0.3)
    if res["ok"]:
        res["feature"] = "notes"
        res["topic"] = topic
    return res


def generate_mcqs(
    subject: str,
    topic: str,
    difficulty: str = "intermediate",
    num_questions: int = 5,
    student_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate validated structured JSON MCQs (4 options, correct answer, explanation)."""
    subject = (subject or "").strip()
    topic = (topic or "").strip()
    if not topic:
        return {"ok": False, "error": "Topic is required.", "error_type": "ValidationError"}
    try:
        n = int(num_questions)
    except (TypeError, ValueError):
        return {"ok": False, "error": "Number of questions must be an integer.", "error_type": "ValidationError"}
    if n < 1 or n > 10:
        return {"ok": False, "error": "Number of questions must be between 1 and 10.", "error_type": "ValidationError"}

    system = (
        "You are an academic quiz generator. Return ONLY valid JSON matching this exact schema:\n"
        '{"topic": "string", "questions": [{"question": "string", "options": ["A", "B", "C", "D"], '
        '"correct_index": 0, "explanation": "string"}]}\n'
        "Rules: exactly 4 distinct options per question, correct_index in 0..3, concise accurate explanations."
    )
    user = (
        f"Subject: {subject or 'General'}\n"
        f"Topic: {topic}\n"
        f"Difficulty: {difficulty}\n"
        f"Number of questions: {n}"
        f"{_format_student_context(student_context)}"
    )
    res = _call_groq(system, user, max_tokens=1600, temperature=0.3, json_mode=True)
    if not res["ok"]:
        return res

    # Strictly validate returned JSON structure
    try:
        raw_json = json.loads(res["content"])
        validated = MCQSet.model_validate(raw_json)
    except (json.JSONDecodeError, ValidationError) as exc:
        return {
            "ok": False,
            "error": f"LLM returned invalid MCQ JSON structure: {exc}",
            "error_type": "ResponseValidationError",
        }

    questions_list = [
        {
            "question": _to_plain_text(q.question),
            "options": [_to_plain_text(o) for o in q.options],
            "correct_index": q.correct_index,
            "explanation": _to_plain_text(q.explanation),
        }
        for q in validated.questions
    ]
    return {
        "ok": True,
        "feature": "mcqs",
        "topic": validated.topic or topic,
        "questions": questions_list,
        "content": json.dumps({"topic": validated.topic or topic, "questions": questions_list}, indent=2),
        "model": res["model"],
        "mode": res["mode"],
        "total_tokens": res.get("total_tokens"),
    }


def explain_concept(
    concept: str,
    subject: str = "",
    academic_level: str = "undergraduate",
    student_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Explain a difficult concept in simple, step-by-step language with examples."""
    concept = (concept or "").strip()
    if not concept:
        return {"ok": False, "error": "Please enter a concept to explain.", "error_type": "ValidationError"}

    system = (
        "You are EduMind AI, a patient educator. Explain difficult ideas in plain, intuitive language. "
        "Do NOT use markdown symbols such as *, **, #, ##, or backticks. "
        "Use these exact numbered headings:\n"
        "1. Simple Explanation\n2. Step-by-Step Breakdown\n3. Real-World Examples\n4. Short Summary"
    )
    user = (
        f"Subject: {subject or 'General'}\n"
        f"Academic Level: {academic_level}\n"
        f"Concept: {concept}"
        f"{_format_student_context(student_context)}"
    )
    res = _call_groq(system, user, max_tokens=950, temperature=0.35)
    if res["ok"]:
        res["feature"] = "explanation"
        res["topic"] = concept
    return res


def summarize_content(
    text: str,
    subject: str = "",
    academic_level: str = "undergraduate",
) -> dict[str, Any]:
    """Summarize student-submitted educational text into revision material."""
    text = (text or "").strip()
    if len(text) < 30:
        return {
            "ok": False,
            "error": "Please paste at least 30 characters of educational text to summarize.",
            "error_type": "ValidationError",
        }
    if len(text) > MAX_TEXT_INPUT_CHARS:
        return {
            "ok": False,
            "error": f"Input text exceeds {MAX_TEXT_INPUT_CHARS} characters. Please submit a shorter section.",
            "error_type": "ValidationError",
        }

    system = (
        "You are an educational summarizer. Summarize ONLY information present in the provided text; "
        "do not invent external facts. Do NOT use markdown symbols such as *, **, #, ##, or backticks. "
        "Use these exact numbered headings:\n"
        "1. Concise Summary\n2. Main Points\n3. Important Definitions\n4. Revision Notes"
    )
    user = (
        f"Subject: {subject or 'General'}\nAcademic Level: {academic_level}\n\n"
        f"Source Text:\n{text}"
    )
    res = _call_groq(system, user, max_tokens=950, temperature=0.2)
    if res["ok"]:
        res["feature"] = "summary"
        res["topic"] = (text[:60] + "...") if len(text) > 60 else text
    return res


def answer_educational_query(
    question: str,
    subject: str = "",
    academic_level: str = "undergraduate",
    student_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer an academic question with reasoning, examples, and epistemic honesty."""
    question = (question or "").strip()
    if not question:
        return {"ok": False, "error": "Please enter a question.", "error_type": "ValidationError"}

    system = (
        "You are EduMind AI, a rigorous educational Q&A assistant. "
        "Write in clean plain human-readable text ONLY (no *, **, #, ##, or backticks). "
        "Explain your reasoning step by step and give a concrete example. "
        "If a question lacks sufficient information or falls outside verifiable facts, "
        "explicitly say so instead of guessing or fabricating facts."
    )
    user = (
        f"Subject: {subject or 'General'}\n"
        f"Academic Level: {academic_level}\n"
        f"Question: {question}"
        f"{_format_student_context(student_context)}"
    )
    res = _call_groq(system, user, max_tokens=900, temperature=0.25)
    if res["ok"]:
        res["feature"] = "qa"
        res["topic"] = question[:120]
    return res
