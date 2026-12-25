import json
from django.shortcuts import render

from apps.accounts.decorators import role_required
from apps.academics.models import AcademicRecord, Attendance
from apps.assessments.models import AssignmentSubmission, QuizAttempt
from apps.ai_services.models import PredictionLog, AIResource, StudyPlan
from apps.ai_services.agent.tools import tool_get_student_metrics, tool_predict_performance


@role_required("student")
def student_dashboard_view(request):
    student = request.user.student_profile
    metrics = tool_get_student_metrics(student)
    records = list(AcademicRecord.objects.filter(student=student).select_related("subject"))
    recent_attendance = Attendance.objects.filter(student=student).select_related("subject")[:6]
    submissions = AssignmentSubmission.objects.filter(student=student).select_related("assignment__subject")[:5]
    quiz_attempts = QuizAttempt.objects.filter(student=student).select_related("quiz__subject")[:5]
    ai_resources = AIResource.objects.filter(student=student)[:4]
    study_plans = StudyPlan.objects.filter(student=student).prefetch_related("items")[:3]
    recent_predictions = PredictionLog.objects.filter(student=student)[:5]

    live_prediction = None
    if records:
        live_prediction = tool_predict_performance(student, metrics)

    chart_labels = [r.subject.code for r in records]
    chart_scores = [round(r.effective_score_20, 2) for r in records]

    context = {
        "student": student,
        "metrics": metrics,
        "records": records,
        "recent_attendance": recent_attendance,
        "submissions": submissions,
        "quiz_attempts": quiz_attempts,
        "ai_resources": ai_resources,
        "study_plans": study_plans,
        "recent_predictions": recent_predictions,
        "live_prediction": live_prediction,
        "chart_labels_json": json.dumps(chart_labels),
        "chart_scores_json": json.dumps(chart_scores),
    }
    return render(request, "students/dashboard.html", context)
