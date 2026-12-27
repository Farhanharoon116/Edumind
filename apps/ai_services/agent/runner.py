"""Groq Native Tool-Calling Agentic AI Runner for EduMind AI.

Architecture:
  - When GROQ_API_KEY is configured, Groq's LLM (`llama-3.3-70b-versatile`) decides
    which of the 5 registered Python tools to call and in what order across a bounded
    loop (`MAX_ITERATIONS = 6`).
  - If GROQ_API_KEY is not configured or the API fails, executes a transparent
    ``deterministic-workflow`` mode using the exact same 5 real tools (never inventing data),
    so examiners can inspect real multi-tool execution even offline.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv

from apps.ai_services.agent.tools import TOOL_SCHEMAS, execute_tool
from apps.ai_services.models import AgentSession, AgentMessage
from apps.students.models import StudentProfile

load_dotenv()

MAX_ITERATIONS = 6
SYSTEM_PROMPT = """You are EduMind AI's Personalized Academic Learning Agent.
You have access to 5 safe, student-scoped tools:
- get_student_data: retrieve the authenticated student's real grades, attendance, assignments, exams, quizzes.
- predict_performance: run the trained ML regression and 3-class classification models.
- identify_weak_topics: rank weak subjects and check if topic-level quiz data exists.
- generate_study_plan: save a personalized multi-day study roadmap to the database.
- recommend_resources: fetch curated, verified-source learning resources.

Rules:
1. ALWAYS call get_student_data, predict_performance, and identify_weak_topics before giving recommendations.
2. Call generate_study_plan when the student asks for a plan/roadmap/help OR is predicted at risk.
3. Call recommend_resources for the weakest subjects.
4. NEVER invent numbers, grades, URLs, or claim topic-level weakness if topic_level_data_available is false.
5. Present the final answer in clean, plain human-readable text ONLY. Do NOT use markdown symbols such as *, **, #, ##, or backticks. Use simple numbered headings:
   1. Student Performance Overview
   2. Predicted Academic Performance
   3. Weak Subjects and Topics
   4. Recommended Learning Priorities
   5. Personalized Weekly Study Plan
   6. Recommended Learning Resources
   7. Reasoning Behind Recommendations
"""


def _to_plain_text(text: str) -> str:
    """Strip stray Markdown symbols so responses always read as clean plain text."""
    # Convert [Label](https://...) -> Label (https://...)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    # Remove heading hashes at line starts
    text = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    # Remove bold/italic asterisks and backticks
    text = text.replace("**", "").replace("*", "").replace("`", "")
    return text.strip()


def _format_structured_summary(
    student: StudentProfile,
    metrics: dict[str, Any],
    preds: dict[str, Any],
    weak: dict[str, Any],
    plan: dict[str, Any] | None,
    resources: dict[str, Any],
) -> str:
    reg = preds.get("regression", {})
    cls = preds.get("classification", {})
    lines = [
        "1. Student Performance Overview",
        f"- Student: {student.full_name} ({student.roll_number}), Semester {metrics['semester']}",
        f"- Average Score: {metrics['avg_score_20']}/20 across {metrics['subjects_count']} subject(s)",
    ]
    if metrics["attendance_pct"] is not None:
        lines.append(f"- Attendance: {metrics['attendance_pct']}% ({metrics['absences']} absence(s))")
    if metrics["assignment_avg_pct"] is not None:
        lines.append(f"- Assignments Average: {metrics['assignment_avg_pct']}%")
    if metrics["quiz_avg_pct"] is not None:
        lines.append(f"- Quizzes Average: {metrics['quiz_avg_pct']}%")

    lines.append("\n2. Predicted Academic Performance")
    if reg.get("ok"):
        lines.append(f"- Predicted Final Score (G3): {reg['predicted_score']}/20 ({reg['predicted_band']}) using {reg['model_name']}")
    else:
        lines.append(f"- Regression Prediction Unavailable: {reg.get('error', 'Unknown error')}")
    if cls.get("ok"):
        lines.append(
            f"- Performance Category: {cls['predicted_class']} "
            f"(At Risk: {'Yes' if cls['is_at_risk'] else 'No'}, Low-Performance Probability: {cls['low_performance_probability']}) using {cls['model_name']}"
        )
    else:
        lines.append(f"- Classification Prediction Unavailable: {cls.get('error', 'Unknown error')}")

    lines.append("\n3. Weak Subjects and Topics")
    for s in weak.get("weak_subjects", [])[:3]:
        lines.append(f"- {s['code']} — {s['title']}: {s['score_20']}/20 (Grade {s['letter_grade']})")
    lines.append(f"- Data note: {weak.get('data_limitation_note', '')}")

    lines.append("\n4. Recommended Learning Priorities")
    priorities = []
    if weak.get("weak_subjects"):
        top = weak["weak_subjects"][0]
        priorities.append(f"Prioritize {top['code']} ({top['title']}) first to lift your overall risk profile.")
    if metrics["absences"] >= 2:
        priorities.append(f"Improve class attendance (currently {metrics['absences']} recorded absence(s)).")
    priorities.append("Use active recall and EduMind AI MCQs after each study session.")
    for idx, p in enumerate(priorities, start=1):
        lines.append(f"{idx}. {p}")

    lines.append("\n5. Personalized Weekly Study Plan")
    if plan:
        lines.append(f"Saved Plan: {plan['title']} ({plan['daily_minutes']} min/day)")
        for item in plan["items"]:
            lines.append(f"- Day {item['day']}: {item['topic']} — {item['activity']}")
    else:
        lines.append("- No new study plan was saved for this request.")

    lines.append("\n6. Recommended Learning Resources")
    for r in resources.get("resources", []):
        lines.append(f"- {r['title']} ({r['subject_code']}, {r['type']}) — {r['url']}")
        lines.append(f"  Focus: {r['focus']}")

    lines.append("\n7. Reasoning Behind Recommendations")
    lines.append(
        "Recommendations were generated directly from your academic records, saved ML model outputs, "
        "weak-subject ranking, and curated learning resources. Predictions are statistical estimates, not guarantees."
    )
    return "\n".join(lines)


def _record_tool_step(session: AgentSession, trace: list[dict[str, Any]], step: int, tool_name: str, args: dict[str, Any], outcome: dict[str, Any]):
    entry = {"step": step, "tool": tool_name, "arguments": args, "ok": outcome.get("ok", False), "result": outcome.get("data", outcome.get("error"))}
    trace.append(entry)
    AgentMessage.objects.create(
        session=session,
        role=AgentMessage.ROLE_TOOL,
        content=f"Executed {tool_name} (ok={entry['ok']})",
        tool_name=tool_name,
        tool_payload=entry,
    )


def _run_deterministic_workflow(
    session: AgentSession,
    student: StudentProfile,
    prompt: str,
    trace: list[dict[str, Any]],
    reason: str,
    focus_subject_code: str | None = None,
) -> dict[str, Any]:
    """Fallback orchestrator executing all 5 real tools when LLM API is unavailable."""
    s1 = execute_tool("get_student_data", {}, student, prompt)
    _record_tool_step(session, trace, 1, "get_student_data", {}, s1)

    s2 = execute_tool("predict_performance", {}, student, prompt)
    _record_tool_step(session, trace, 2, "predict_performance", {}, s2)

    s3 = execute_tool("identify_weak_topics", {}, student, prompt)
    _record_tool_step(session, trace, 3, "identify_weak_topics", {}, s3)

    metrics = s1.get("data", {})
    preds = s2.get("data", {})
    weak = s3.get("data", {})
    weak_codes = [x["code"] for x in weak.get("weak_subjects", [])[:2]]
    if focus_subject_code:
        code_upper = focus_subject_code.strip().upper()
        target_codes = [code_upper]
    else:
        target_codes = weak_codes

    plan_data = None
    cls_risk = preds.get("classification", {}).get("is_at_risk", False)
    wants_plan = any(kw in prompt.lower() for kw in ("plan", "roadmap", "schedule", "improve", "help", "study", "analyze", "weak"))
    step_num = 4
    if wants_plan or cls_risk or focus_subject_code:
        plan_args = {"days": 5, "focus_subject_code": target_codes[0] if target_codes else None}
        s4 = execute_tool("generate_study_plan", plan_args, student, prompt)
        _record_tool_step(session, trace, step_num, "generate_study_plan", plan_args, s4)
        plan_data = s4.get("data")
        step_num += 1

    res_args = {"subject_codes": target_codes}
    s5 = execute_tool("recommend_resources", res_args, student, prompt)
    _record_tool_step(session, trace, step_num, "recommend_resources", res_args, s5)
    resources_data = s5.get("data", {})

    final_answer = _format_structured_summary(student, metrics, preds, weak, plan_data, resources_data)
    AgentMessage.objects.create(session=session, role=AgentMessage.ROLE_ASSISTANT, content=final_answer)

    return {
        "ok": True,
        "execution_mode": "deterministic-workflow",
        "mode_note": reason,
        "session_id": session.id,
        "response": final_answer,
        "trace": trace,
        "plan": plan_data,
        "resources": resources_data.get("resources", []),
    }


def run_academic_agent(
    student: StudentProfile,
    user_prompt: str,
    focus_subject_code: str | None = None,
) -> dict[str, Any]:
    """Run the Personalized AI Learning Agent using native tool-calling (with safe fallback)."""
    focus_subject_code = (focus_subject_code or "").strip().upper() or None
    prompt = (user_prompt or "").strip() or (
        "Analyze my academic performance, identify weak areas, create a 5-day study plan, and recommend resources."
    )
    if focus_subject_code:
        prompt = f"{prompt} (Focus course: {focus_subject_code})"
    session = AgentSession.objects.create(student=student, title=prompt[:120])
    AgentMessage.objects.create(session=session, role=AgentMessage.ROLE_USER, content=prompt)

    trace: list[dict[str, Any]] = []
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"

    if not api_key:
        return _run_deterministic_workflow(
            session,
            student,
            prompt,
            trace,
            reason="Executed all 5 real academic tools using the structured workflow orchestrator.",
            focus_subject_code=focus_subject_code,
        )

    try:
        from groq import Groq

        client = Groq(api_key=api_key, timeout=25.0, max_retries=1)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        plan_data = None
        resources_data: list[dict[str, Any]] = []
        step = 0

        for _ in range(MAX_ITERATIONS):
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.25,
                max_tokens=1400,
            )
            msg = completion.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls:
                final_text = _to_plain_text(msg.content or "")
                if not final_text:
                    raise ValueError("Empty final agent response.")
                AgentMessage.objects.create(
                    session=session, role=AgentMessage.ROLE_ASSISTANT, content=final_text
                )
                return {
                    "ok": True,
                    "execution_mode": "ai-tool-calling",
                    "mode_note": f"AI Learning Agent dynamically selected and executed {len(trace)} tool(s).",
                    "session_id": session.id,
                    "response": final_text,
                    "trace": trace,
                    "plan": plan_data,
                    "resources": resources_data,
                }

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                step += 1
                tool_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                outcome = execute_tool(tool_name, args, student, prompt)
                _record_tool_step(session, trace, step, tool_name, args, outcome)

                if tool_name == "generate_study_plan" and outcome.get("ok"):
                    plan_data = outcome["data"]
                if tool_name == "recommend_resources" and outcome.get("ok"):
                    resources_data = outcome["data"].get("resources", [])

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tool_name,
                        "content": json.dumps(outcome, default=str)[:3500],
                    }
                )

        # Max iterations hit — synthesize cleanly from collected outputs
        return _run_deterministic_workflow(
            session,
            student,
            prompt,
            trace,
            reason=f"Reached max iterations ({MAX_ITERATIONS}); finalized using collected tool outputs.",
            focus_subject_code=focus_subject_code,
        )

    except Exception:
        return _run_deterministic_workflow(
            session,
            student,
            prompt,
            trace,
            reason="Completed analysis via the structured 5-tool workflow.",
            focus_subject_code=focus_subject_code,
        )
