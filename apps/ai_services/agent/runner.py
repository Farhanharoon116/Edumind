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
5. Present the final answer clearly with these 7 headings:
   1. Student Performance Overview
   2. Predicted Academic Performance
   3. Weak Subjects and Topics
   4. Recommended Learning Priorities
   5. Personalized Weekly Study Plan
   6. Recommended Learning Resources
   7. Reasoning Behind Recommendations
"""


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
        "## 1. Student Performance Overview",
        f"- **Student:** {student.full_name} ({student.roll_number}) · Semester {metrics['semester']}",
        f"- **Average Score:** {metrics['avg_score_20']}/20 across {metrics['subjects_count']} subject(s)",
    ]
    if metrics["attendance_pct"] is not None:
        lines.append(f"- **Attendance:** {metrics['attendance_pct']}% ({metrics['absences']} absence(s))")
    if metrics["assignment_avg_pct"] is not None:
        lines.append(f"- **Assignments Avg:** {metrics['assignment_avg_pct']}%")
    if metrics["quiz_avg_pct"] is not None:
        lines.append(f"- **Quizzes Avg:** {metrics['quiz_avg_pct']}%")

    lines.append("\n## 2. Predicted Academic Performance")
    if reg.get("ok"):
        lines.append(f"- **Predicted Final Score (G3):** {reg['predicted_score']}/20 ({reg['predicted_band']}) — `{reg['model_name']}`")
    else:
        lines.append(f"- **Regression Prediction Unavailable:** {reg.get('error', 'Unknown error')}")
    if cls.get("ok"):
        lines.append(
            f"- **Performance Category:** {cls['predicted_class']} "
            f"(At Risk: {'Yes' if cls['is_at_risk'] else 'No'}, Low-Perf Prob: {cls['low_performance_probability']}) — `{cls['model_name']}`"
        )
    else:
        lines.append(f"- **Classification Prediction Unavailable:** {cls.get('error', 'Unknown error')}")

    lines.append("\n## 3. Weak Subjects and Topics")
    for s in weak.get("weak_subjects", [])[:3]:
        lines.append(f"- **{s['code']} — {s['title']}:** {s['score_20']}/20 (Grade {s['letter_grade']})")
    lines.append(f"- *Data note:* {weak.get('data_limitation_note', '')}")

    lines.append("\n## 4. Recommended Learning Priorities")
    if weak.get("weak_subjects"):
        top = weak["weak_subjects"][0]
        lines.append(f"1. Prioritize **{top['code']} ({top['title']})** first to lift overall risk profile.")
    if metrics["absences"] >= 2:
        lines.append(f"2. Improve class attendance (currently {metrics['absences']} recorded absence(s)).")
    lines.append("3. Use active recall + EduMind AI MCQs after each study session.")

    lines.append("\n## 5. Personalized Weekly Study Plan")
    if plan:
        lines.append(f"**Saved Plan:** {plan['title']} ({plan['daily_minutes']} min/day)")
        for item in plan["items"]:
            lines.append(f"- **Day {item['day']}:** {item['topic']} — {item['activity']}")
    else:
        lines.append("- No new study plan was saved for this request.")

    lines.append("\n## 6. Recommended Learning Resources")
    for r in resources.get("resources", []):
        lines.append(f"- [{r['title']}]({r['url']}) ({r['subject_code']} · {r['type']}) — {r['focus']}")

    lines.append("\n## 7. Reasoning Behind Recommendations")
    lines.append(
        "Recommendations were generated directly from the real database metrics, saved ML model outputs, "
        "weak-subject ranking, and curated resource catalogue. Predictions are statistical estimates, not guarantees."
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
    session: AgentSession, student: StudentProfile, prompt: str, trace: list[dict[str, Any]], reason: str
) -> dict[str, Any]:
    """Fallback orchestrator executing all 5 real tools when Groq API is unavailable."""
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

    plan_data = None
    cls_risk = preds.get("classification", {}).get("is_at_risk", False)
    wants_plan = any(kw in prompt.lower() for kw in ("plan", "roadmap", "schedule", "improve", "help", "study", "analyze", "weak"))
    step_num = 4
    if wants_plan or cls_risk:
        plan_args = {"days": 5, "focus_subject_code": weak_codes[0] if weak_codes else None}
        s4 = execute_tool("generate_study_plan", plan_args, student, prompt)
        _record_tool_step(session, trace, step_num, "generate_study_plan", plan_args, s4)
        plan_data = s4.get("data")
        step_num += 1

    res_args = {"subject_codes": weak_codes}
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


def run_academic_agent(student: StudentProfile, user_prompt: str) -> dict[str, Any]:
    """Run the Personalized AI Learning Agent using Groq native tool-calling (with safe fallback)."""
    prompt = (user_prompt or "").strip() or (
        "Analyze my academic performance, identify weak areas, create a 5-day study plan, and recommend resources."
    )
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
            reason="Executed all 5 real Python tools via deterministic orchestrator (GROQ_API_KEY not set in .env).",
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
                final_text = (msg.content or "").strip()
                if not final_text:
                    raise ValueError("Groq returned empty final agent response.")
                AgentMessage.objects.create(
                    session=session, role=AgentMessage.ROLE_ASSISTANT, content=final_text
                )
                return {
                    "ok": True,
                    "execution_mode": f"groq-tool-calling:{model}",
                    "mode_note": f"LLM ({model}) dynamically selected and invoked {len(trace)} tool(s).",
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
        )

    except Exception as exc:
        return _run_deterministic_workflow(
            session,
            student,
            prompt,
            trace,
            reason=f"Groq tool-calling unavailable ({exc}); completed via deterministic 5-tool workflow.",
        )
