"""Reproducible Agentic AI Demonstration on real seeded student (sara_student).

Saves the full sanitized execution log (initial request, every tool call, args,
returned outputs, and final personalized roadmap) to reports/agent/demo_execution_log.json
for SMIT examination presentation.
"""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django
django.setup()

from apps.ai_services.agent.runner import run_academic_agent
from apps.ai_services.agent.tools import execute_tool
from apps.students.models import StudentProfile


def main():
    student = StudentProfile.objects.get(user__username="sara_student")
    request_text = (
        "Analyze my academic performance, predict my expected grade, identify my weak areas, "
        "create a personalized 5-day study plan, and recommend learning resources."
    )

    print("=== EduMind AI — Reproducible Agentic AI Demo ===")
    print(f"Student : {student.full_name} ({student.roll_number})")
    print(f"Request : {request_text}\n")

    # Also verify unauthorized/unknown tool rejection
    bad_tool = execute_tool("drop_database", {}, student, request_text)
    assert bad_tool["ok"] is False
    print("Security check — unauthorized tool rejected OK:", bad_tool["error"])

    result = run_academic_agent(student, request_text)
    assert result["ok"] is True, result

    print(f"\nExecution Mode : {result['execution_mode']}")
    print(f"Mode Note      : {result['mode_note']}")
    print(f"Tool Calls     : {len(result['trace'])}\n")

    for step in result["trace"]:
        print(f"  [Step {step['step']}] {step['tool']}({step['arguments']}) -> ok={step['ok']}")

    print("\n--- Final Structured Response ---")
    print(result["response"])

    out_dir = PROJECT_ROOT / "reports" / "agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "demo_execution_log.json"
    sanitized_log = {
        "student_roll_number": student.roll_number,
        "initial_request": request_text,
        "execution_mode": result["execution_mode"],
        "mode_note": result["mode_note"],
        "session_id": result["session_id"],
        "tool_calls_count": len(result["trace"]),
        "trace": result["trace"],
        "final_response": result["response"],
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(sanitized_log, f, indent=2, default=str)

    print(f"\nSaved execution log: {log_path}")


if __name__ == "__main__":
    main()
