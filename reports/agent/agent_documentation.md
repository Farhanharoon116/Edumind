# EduMind AI — Agentic AI Documentation

## Why This Qualifies as Agentic AI (Not a Chatbot)
A standard chatbot only generates text in a single prompt→response turn. EduMind AI's **Personalized AI Learning Assistant** is genuinely **agentic** because it:
1. **Perceives real state:** Reads live grades, attendance, assignments, exams, and quiz history from SQLite.
2. **Uses external models & tools:** Calls 5 structured Python tools including trained scikit-learn ML pipelines and a curated resource catalogue.
3. **Decides multi-step actions:** With `GROQ_API_KEY` set, Groq's `llama-3.3-70b-versatile` dynamically chooses which tools to call and in what order (`tool_choice="auto"`, bounded loop `MAX_ITERATIONS=6`).
4. **Modifies persistent state:** Generates and writes a structured `StudyPlan` + `StudyPlanItem` roadmap into the database, plus logs every tool call to `AgentMessage`.
5. **Respects safety boundaries:** Every tool is strictly scoped to the authenticated Django `StudentProfile`; unauthorized/unknown tools are rejected.

## The 5 Registered Tools (`apps/ai_services/agent/tools.py`)
| # | Tool Name | Purpose | Writes DB? |
| :---: | :--- | :--- | :---: |
| 1 | `get_student_data()` | Subject grades, attendance, absences, assignments, exams, quizzes | No |
| 2 | `predict_performance()` | Calls saved ML regression & 3-class classification pipelines | No |
| 3 | `identify_weak_topics()` | Ranks weak subjects & explicitly discloses if topic-level data exists | No |
| 4 | `generate_study_plan(days, available_hours_per_week, focus_subject_code)` | Creates personalized multi-day roadmap | **Yes** (`StudyPlan`, `StudyPlanItem`) |
| 5 | `recommend_resources(subject_codes)` | Looks up curated official-documentation URLs (zero invented links) | No |

## Execution Modes (Transparent)
- **`groq-tool-calling:<model>`** — active when `GROQ_API_KEY` is configured in `.env`. Groq decides tool order and arguments natively.
- **`deterministic-workflow`** — active when `GROQ_API_KEY` is not set or the API is unreachable. Executes the exact same 5 real tools against SQLite & ML models so the live multi-tool demo still runs truthfully offline.

## Security & Reliability Guardrails
- Authenticated Django session supplies `StudentProfile` (LLM cannot pass `student_id`).
- Strict tool allowlist (`execute_tool()` rejects unknown tools like `drop_database`).
- Argument validation and clamping (`days` in `3..7`, `daily_minutes` in `30..120`).
- Bounded loop (`MAX_ITERATIONS = 6`) prevents infinite tool-calling cycles.
- Sensitive fields (password hash, email) are never passed to the LLM or logged.

## Reproducible Demonstration
Run:
```bash
.venv/bin/python scripts/demo_agent.py
```
This runs the full 5-tool workflow on real seeded student `sara_student` (`SMIT-2026-002`, at risk) and saves the sanitized trace to `reports/agent/demo_execution_log.json`.
