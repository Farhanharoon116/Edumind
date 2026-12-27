"""Safe, student-scoped tools & JSON tool schemas for EduMind AI Agentic AI.

Security guarantee:
  The LLM NEVER receives unrestricted database access and CANNOT supply a student_id.
  Every tool executes strictly scoped to the authenticated Django ``StudentProfile``.

Five required tools:
  1. get_student_data()
  2. predict_performance()
  3. identify_weak_topics()
  4. generate_study_plan(days, available_hours_per_week, focus_subject_code)
  5. recommend_resources(subject_codes)
"""

from __future__ import annotations

from typing import Any

from apps.academics.models import AcademicRecord, Attendance, ExamResult, Subject
from apps.assessments.models import AssignmentSubmission, QuizAttempt
from apps.ai_services.agent.resources import CURATED_RESOURCES
from apps.ai_services.ml.predictor import predict_student_score, classify_student_performance
from apps.ai_services.models import StudyPlan, StudyPlanItem
from apps.students.models import StudentProfile


# OpenAI/Groq native function-calling tool definitions
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_student_data",
            "description": (
                "Retrieve the authenticated student's subject-wise grades, attendance rate, "
                "absences, assignment scores, exam results, quiz history, and study habits."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_performance",
            "description": (
                "Run the trained scikit-learn ML regression and 3-class classification models "
                "on the student's current academic metrics to predict final score and risk status."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "identify_weak_topics",
            "description": (
                "Analyze subject-level grades and any available quiz/assignment records to rank "
                "weak subjects and report whether topic-level data actually exists."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_study_plan",
            "description": (
                "Create and save a personalized multi-day study roadmap in the database based on "
                "weak subjects, available weekly study hours, and academic priorities."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "days": {
                        "type": "integer",
                        "description": "Number of study days in the roadmap (3 to 7).",
                        "default": 5,
                    },
                    "available_hours_per_week": {
                        "type": "number",
                        "description": "Optional weekly study hours override.",
                    },
                    "focus_subject_code": {
                        "type": "string",
                        "description": "Optional subject code to prioritize first (e.g., AI-301).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_resources",
            "description": (
                "Recommend curated, verified-source learning resources matched to the student's "
                "weak or specified subject codes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subject_codes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of subject codes (e.g., ['AI-301', 'DS-201']).",
                    }
                },
                "required": [],
            },
        },
    },
]


def build_ml_features_from_student(
    student: StudentProfile, g1: float, g2: float, absences: int
) -> dict[str, Any]:
    """Map database student metrics to the UCI ML pipeline feature schema."""
    hours = float(student.study_hours_per_week)
    studytime = 1 if hours < 2 else 2 if hours < 5 else 3 if hours < 10 else 4
    return {
        "school": "GP",
        "sex": "M",
        "age": min(max(int(student.age), 15), 22),
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 3,
        "Fedu": 3,
        "Mjob": "services",
        "Fjob": "services",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": studytime,
        "failures": min(max(int(student.past_failures), 0), 3),
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 2,
        "health": 4,
        "absences": min(max(int(absences), 0), 93),
        "G1": round(min(max(float(g1), 0.0), 20.0), 1),
        "G2": round(min(max(float(g2), 0.0), 20.0), 1),
    }


def tool_get_student_metrics(student: StudentProfile) -> dict[str, Any]:
    """Tool 1: Retrieve real student academic history (no sensitive credentials/email)."""
    records = list(AcademicRecord.objects.filter(student=student).select_related("subject"))
    attendance_qs = Attendance.objects.filter(student=student)
    total_att = attendance_qs.count()
    present_att = attendance_qs.filter(
        status__in=[Attendance.STATUS_PRESENT, Attendance.STATUS_LATE]
    ).count()
    absences = attendance_qs.filter(status=Attendance.STATUS_ABSENT).count()
    att_pct = round((present_att / total_att) * 100.0, 1) if total_att else None

    avg_g1 = round(sum(r.g1_score for r in records) / len(records), 2) if records else 10.0
    avg_g2 = round(sum(r.g2_score for r in records) / len(records), 2) if records else 10.0
    avg_score_20 = (
        round(sum(r.effective_score_20 for r in records) / len(records), 2) if records else 0.0
    )

    submissions = [
        {
            "assignment": s.assignment.title,
            "subject_code": s.assignment.subject.code,
            "percentage": s.percentage,
        }
        for s in AssignmentSubmission.objects.filter(student=student).select_related(
            "assignment__subject"
        )
        if s.percentage is not None
    ]
    assignment_avg = (
        round(sum(x["percentage"] for x in submissions) / len(submissions), 1)
        if submissions
        else None
    )

    exams = [
        {
            "title": e.exam_title,
            "subject_code": e.subject.code,
            "percentage": e.percentage,
            "date": str(e.exam_date),
        }
        for e in ExamResult.objects.filter(student=student).select_related("subject")[:10]
    ]

    quizzes = [
        {
            "quiz": q.quiz.title,
            "subject_code": q.quiz.subject.code,
            "score_pct": q.score_pct,
        }
        for q in QuizAttempt.objects.filter(student=student).select_related("quiz__subject")[:10]
    ]
    quiz_avg = (
        round(sum(q["score_pct"] for q in quizzes) / len(quizzes), 1) if quizzes else None
    )

    enrolled_count = student.enrollments.values("subject_id").distinct().count()

    return {
        "program": student.program,
        "semester": student.semester,
        "subjects_count": enrolled_count,
        "graded_subjects_count": len(records),
        "subject_grades": [
            {
                "code": r.subject.code,
                "title": r.subject.title,
                "term": r.term,
                "g1": r.g1_score,
                "g2": r.g2_score,
                "g3": r.g3_score,
                "effective_score_20": r.effective_score_20,
                "letter_grade": r.letter_grade,
            }
            for r in records
        ],
        "avg_g1": avg_g1,
        "avg_g2": avg_g2,
        "avg_score_20": avg_score_20,
        "attendance_pct": att_pct,
        "attendance_records_total": total_att,
        "absences": absences,
        "assignment_avg_pct": assignment_avg,
        "graded_assignments": submissions,
        "exam_results": exams,
        "quiz_avg_pct": quiz_avg,
        "quiz_attempts": quizzes,
        "study_hours_per_week": student.study_hours_per_week,
        "past_failures": student.past_failures,
    }


def tool_get_weak_subjects(student: StudentProfile) -> list[dict[str, Any]]:
    """Return subject-level ranking from lowest to highest score."""
    records = AcademicRecord.objects.filter(student=student).select_related("subject")
    ranked = sorted(records, key=lambda r: r.effective_score_20)
    return [
        {
            "subject_id": r.subject_id,
            "code": r.subject.code,
            "title": r.subject.title,
            "score_20": r.effective_score_20,
            "letter_grade": r.letter_grade,
            "is_at_risk": r.is_at_risk,
        }
        for r in ranked
    ]


def tool_identify_weak_topics(student: StudentProfile) -> dict[str, Any]:
    """Tool 3: Identify weak subjects AND disclose whether topic-level data exists."""
    weak_subjects = tool_get_weak_subjects(student)
    low_quizzes = [
        {
            "subject_code": qa.quiz.subject.code,
            "quiz_title": qa.quiz.title,
            "score_pct": qa.score_pct,
        }
        for qa in QuizAttempt.objects.filter(student=student, score_pct__lt=60).select_related(
            "quiz__subject"
        )
    ]
    topic_data_available = len(low_quizzes) > 0
    return {
        "weak_subjects": [s for s in weak_subjects if s["is_at_risk"] or s["score_20"] < 12.0]
        or weak_subjects[:1],
        "all_subjects_ranked": weak_subjects,
        "topic_level_data_available": topic_data_available,
        "weak_quizzes_below_60pct": low_quizzes,
        "data_limitation_note": (
            "Topic-level quiz weaknesses were included above."
            if topic_data_available
            else "Only subject-level academic records exist for this student; no topic-level weakness is claimed."
        ),
    }


def tool_predict_performance(
    student: StudentProfile, metrics: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Tool 2: Invoke saved ML regression and classification pipelines."""
    if metrics is None:
        metrics = tool_get_student_metrics(student)
    features = build_ml_features_from_student(
        student,
        g1=metrics["avg_g1"],
        g2=metrics["avg_g2"],
        absences=metrics["absences"],
    )
    reg = predict_student_score(features)
    cls = classify_student_performance(features)
    return {
        "regression": reg,
        "classification": cls,
        "inputs_used": {
            "G1": features["G1"],
            "G2": features["G2"],
            "absences": features["absences"],
            "studytime": features["studytime"],
            "failures": features["failures"],
        },
    }


def tool_generate_study_plan(
    student: StudentProfile,
    goal: str = "Improve weak academic areas",
    days: int = 5,
    available_hours_per_week: float | None = None,
    focus_subject_code: str | None = None,
) -> dict[str, Any]:
    """Tool 4: Create and persist a personalized multi-day StudyPlan in SQLite."""
    try:
        days = max(3, min(int(days), 7))
    except (TypeError, ValueError):
        days = 5

    hours = (
        float(available_hours_per_week)
        if available_hours_per_week is not None
        else float(student.study_hours_per_week)
    )
    daily_minutes = max(30, min(int((hours * 60) / days), 120))

    weak_subjects = tool_get_weak_subjects(student)
    if focus_subject_code:
        prioritized = [s for s in weak_subjects if s["code"].upper() == focus_subject_code.upper()]
        others = [s for s in weak_subjects if s["code"].upper() != focus_subject_code.upper()]
        weak_subjects = prioritized + others

    target_subject = (
        Subject.objects.filter(pk=weak_subjects[0]["subject_id"]).first()
        if weak_subjects
        else None
    )
    subject_label = (
        f"{weak_subjects[0]['code']} — {weak_subjects[0]['title']}"
        if weak_subjects
        else "Core Subjects"
    )

    plan = StudyPlan.objects.create(
        student=student,
        subject=target_subject,
        title=f"{days}-Day Roadmap: {subject_label}",
        goal=goal[:500],
        created_by_agent=True,
    )

    focus_list = [s["title"] for s in weak_subjects[:3]] or [
        "Core Concepts",
        "Practice Exercises",
        "Exam Revision",
    ]
    activities = [
        ("Diagnostic Review", "Review previous mistakes, lecture highlights, and past grades."),
        ("Core Concept Notes", "Summarize key definitions, formulas, and one worked example."),
        ("Active Practice", "Solve 5–8 problems independently before checking solutions."),
        ("Self-Testing Quiz", "Generate MCQs in EduMind AI and review every missed question."),
        ("Timed Mock & Recap", "Complete a timed mini-assessment and refine revision sheets."),
        ("Weak-Area Reinforcement", "Revisit the most challenging sub-problem from this week."),
        ("Weekly Consolidation", "Create a 1-page cheat sheet covering all key takeaways."),
    ]

    items_out = []
    for day in range(1, days + 1):
        label, desc = activities[(day - 1) % len(activities)]
        topic_name = f"{focus_list[(day - 1) % len(focus_list)]}: {label}"
        StudyPlanItem.objects.create(
            plan=plan,
            day_number=day,
            topic=topic_name[:150],
            activity=desc,
            duration_minutes=daily_minutes,
        )
        items_out.append({"day": day, "topic": topic_name, "duration_minutes": daily_minutes, "activity": desc})

    return {
        "plan_id": plan.id,
        "title": plan.title,
        "days": days,
        "daily_minutes": daily_minutes,
        "items": items_out,
    }


def tool_recommend_resources(
    student: StudentProfile, subject_codes: list[str] | None = None
) -> dict[str, Any]:
    """Tool 5: Recommend curated official/verified-source learning resources."""
    codes: list[str] = []
    if subject_codes:
        codes = [str(c).strip().upper() for c in subject_codes if str(c).strip()]
    else:
        weak = tool_get_weak_subjects(student)
        codes = [s["code"].upper() for s in weak[:2]]

    recommendations: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for code in codes:
        for res in CURATED_RESOURCES.get(code, []):
            if res["url"] not in seen_urls:
                seen_urls.add(res["url"])
                recommendations.append({"subject_code": code, **res})

    # Always include 1-2 general study/stats resources if catalogue match is small
    if len(recommendations) < 2:
        for res in CURATED_RESOURCES["GENERAL"]:
            if res["url"] not in seen_urls:
                seen_urls.add(res["url"])
                recommendations.append({"subject_code": "GENERAL", **res})

    return {
        "subject_codes_checked": codes,
        "resources": recommendations,
        "source_note": "Curated from official documentation and established free learning platforms.",
    }


def execute_tool(
    tool_name: str, arguments: dict[str, Any] | None, student: StudentProfile, goal: str
) -> dict[str, Any]:
    """Validate tool name/arguments and execute strictly scoped to ``student``."""
    args = arguments if isinstance(arguments, dict) else {}
    if tool_name == "get_student_data":
        return {"ok": True, "data": tool_get_student_metrics(student)}
    if tool_name == "predict_performance":
        return {"ok": True, "data": tool_predict_performance(student)}
    if tool_name == "identify_weak_topics":
        return {"ok": True, "data": tool_identify_weak_topics(student)}
    if tool_name == "generate_study_plan":
        return {
            "ok": True,
            "data": tool_generate_study_plan(
                student,
                goal=goal,
                days=args.get("days", 5),
                available_hours_per_week=args.get("available_hours_per_week"),
                focus_subject_code=args.get("focus_subject_code"),
            ),
        }
    if tool_name == "recommend_resources":
        codes = args.get("subject_codes")
        if codes is not None and not isinstance(codes, list):
            return {"ok": False, "error": "subject_codes must be a list of strings."}
        return {"ok": True, "data": tool_recommend_resources(student, subject_codes=codes)}
    return {"ok": False, "error": f"Unauthorized or unknown tool: '{tool_name}'."}
