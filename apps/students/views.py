import json
from django.contrib import messages
from django.core.cache import cache
from django.db import transaction
from django.shortcuts import render, redirect, get_object_or_404
from django.utils import timezone

from apps.accounts.decorators import role_required
from apps.academics.models import (
    AcademicRecord,
    Attendance,
    ClassSchedule,
    Enrollment,
    EnrollmentRequest,
    Notification,
    Subject,
)
from apps.assessments.models import AssignmentSubmission, QuizAttempt
from apps.ai_services.models import PredictionLog, AIResource, StudyPlan
from apps.ai_services.agent.tools import tool_get_student_metrics


@role_required("student")
def student_dashboard_view(request):
    student = request.user.student_profile
    now = timezone.localtime(timezone.now())
    metrics = tool_get_student_metrics(student)
    records = list(AcademicRecord.objects.filter(student=student).select_related("subject"))
    recent_attendance = Attendance.objects.filter(student=student).select_related("subject")[:6]
    submissions = AssignmentSubmission.objects.filter(student=student).select_related("assignment__subject")[:5]
    quiz_attempts = QuizAttempt.objects.filter(student=student).select_related("quiz__subject")[:5]
    ai_resources = AIResource.objects.filter(student=student)[:4]
    study_plans = StudyPlan.objects.filter(student=student).prefetch_related("items")[:3]
    recent_predictions = list(PredictionLog.objects.filter(student=student)[:6])

    # Today's scheduled classes for this student's enrolled subjects
    enrolled_subject_ids = list(
        student.enrollments.values_list("subject_id", flat=True).distinct()
    )
    today_schedules = list(
        ClassSchedule.objects.filter(
            subject_id__in=enrolled_subject_ids, day_of_week=now.weekday()
        ).select_related("subject")
    )
    for sched in today_schedules:
        sched.is_live_flag = sched.is_live_now(now)

    # Read cached/latest predictions straight from SQLite instead of blocking
    # the dashboard login redirect with a cold ML pipeline unpickle.
    last_reg = next((p for p in recent_predictions if p.model_type == PredictionLog.MODEL_ML_REG), None)
    last_cls = next((p for p in recent_predictions if p.model_type == PredictionLog.MODEL_ML_CLS), None)
    live_prediction = None
    if last_reg or last_cls:
        live_prediction = {
            "regression": {
                "ok": last_reg is not None,
                "predicted_score": last_reg.predicted_value if last_reg else None,
            },
            "classification": {
                "ok": last_cls is not None,
                "predicted_class": last_cls.predicted_label if last_cls else "",
                "is_at_risk": bool(last_cls and last_cls.predicted_label == "Low Performance"),
            },
        }

    chart_labels = [r.subject.code for r in records]
    chart_scores = [round(r.effective_score_20, 2) for r in records]

    context = {
        "student": student,
        "today_display": now.strftime("%A, %b %d"),
        "today_schedules": today_schedules,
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


@role_required("student")
def student_attendance_view(request):
    """Detailed date-wise attendance history with subject-wise filtering."""
    student = request.user.student_profile
    enrolled_subjects = Subject.objects.filter(enrollments__student=student).distinct()
    selected_subject_id = request.GET.get("subject", "").strip()

    logs = Attendance.objects.filter(student=student).select_related("subject")
    selected_subject = None
    if selected_subject_id.isdigit():
        selected_subject = enrolled_subjects.filter(pk=int(selected_subject_id)).first()
        if selected_subject:
            logs = logs.filter(subject=selected_subject)

    total = logs.count()
    present_count = logs.filter(status=Attendance.STATUS_PRESENT).count()
    late_count = logs.filter(status=Attendance.STATUS_LATE).count()
    absent_count = logs.filter(status=Attendance.STATUS_ABSENT).count()
    att_pct = round(((present_count + late_count) / total) * 100.0, 1) if total else None

    return render(
        request,
        "students/attendance.html",
        {
            "enrolled_subjects": enrolled_subjects,
            "selected_subject": selected_subject,
            "logs": logs,
            "total": total,
            "present_count": present_count,
            "late_count": late_count,
            "absent_count": absent_count,
            "att_pct": att_pct,
        },
    )


@role_required("student")
def join_class_view(request):
    """Student joins a class via unique code (preview -> pending request, never auto-enroll)."""
    student = request.user.student_profile
    preview_subject = None
    error = None

    if request.method == "POST":
        action = request.POST.get("action", "lookup")
        code = request.POST.get("join_code", "").strip().upper()

        # Simple anti-guessing throttle: 10 attempts per 5 minutes per user
        rate_key = f"join_code_attempts_{request.user.id}"
        attempts = cache.get(rate_key, 0)
        if attempts >= 10:
            error = "Too many code attempts. Please wait a few minutes before trying again."
        elif not code:
            error = "Please enter a class joining code."
        else:
            subject = Subject.objects.select_related("teacher__user").filter(join_code=code).first()
            if not subject:
                cache.set(rate_key, attempts + 1, timeout=300)
                error = "Invalid joining code. Please double-check the code with your teacher."
            elif not subject.join_code_active:
                error = "This joining code has been deactivated by the teacher."
            elif Enrollment.objects.filter(student=student, subject=subject).exists():
                error = f"You are already enrolled in {subject.code} — {subject.title}."
            elif EnrollmentRequest.objects.filter(
                student=student, subject=subject, status=EnrollmentRequest.STATUS_PENDING
            ).exists():
                error = f"You already have a pending request or invitation for {subject.code}."
            elif action == "lookup":
                preview_subject = subject
            elif action == "confirm":
                EnrollmentRequest.objects.create(
                    subject=subject,
                    student=student,
                    initiated_by=request.user,
                    origin=EnrollmentRequest.ORIGIN_JOIN_CODE,
                    status=EnrollmentRequest.STATUS_PENDING,
                )
                if subject.teacher:
                    Notification.objects.create(
                        recipient=subject.teacher.user,
                        title=f"New Join Request: {subject.code}",
                        message=f"{student.full_name} ({student.roll_number}) requested to join {subject.code}.",
                        link="/academics/subjects/",
                    )
                messages.success(
                    request,
                    f"Enrollment request submitted for {subject.code} — {subject.title}. Waiting for teacher approval.",
                )
                return redirect("students:join_class")

    incoming_invites = EnrollmentRequest.objects.filter(
        student=student,
        origin=EnrollmentRequest.ORIGIN_TEACHER_INVITE,
    ).select_related("subject__teacher__user")
    my_requests = EnrollmentRequest.objects.filter(
        student=student,
        origin=EnrollmentRequest.ORIGIN_JOIN_CODE,
    ).select_related("subject__teacher__user")

    return render(
        request,
        "students/join_class.html",
        {
            "preview_subject": preview_subject,
            "error": error,
            "incoming_invites": incoming_invites,
            "my_requests": my_requests,
        },
    )


@role_required("student")
def respond_invitation_view(request, pk, decision):
    """Student accepts/rejects a teacher invitation or cancels their own pending join request."""
    student = request.user.student_profile
    req = get_object_or_404(EnrollmentRequest, pk=pk, student=student)
    if request.method != "POST":
        return redirect("students:join_class")
    if req.status != EnrollmentRequest.STATUS_PENDING:
        messages.info(request, "This request has already been processed.")
        return redirect("students:join_class")

    with transaction.atomic():
        if req.origin == EnrollmentRequest.ORIGIN_TEACHER_INVITE and decision == "approve":
            Enrollment.objects.get_or_create(
                student=student,
                subject=req.subject,
                defaults={"semester": student.semester},
            )
            req.status = EnrollmentRequest.STATUS_APPROVED
            if req.subject.teacher:
                Notification.objects.create(
                    recipient=req.subject.teacher.user,
                    title=f"Invitation Accepted: {req.subject.code}",
                    message=f"{student.full_name} accepted your invitation to join {req.subject.code}.",
                    link="/academics/subjects/",
                )
            messages.success(request, f"You have joined {req.subject.code} — {req.subject.title}!")
        elif req.origin == EnrollmentRequest.ORIGIN_TEACHER_INVITE and decision == "reject":
            req.status = EnrollmentRequest.STATUS_REJECTED
            messages.info(request, f"Invitation to {req.subject.code} declined.")
        elif req.origin == EnrollmentRequest.ORIGIN_JOIN_CODE and decision == "cancel":
            req.status = EnrollmentRequest.STATUS_CANCELLED
            messages.info(request, f"Cancelled your request to join {req.subject.code}.")
        else:
            messages.error(request, "Invalid action for this request.")
            return redirect("students:join_class")

        req.responded_at = timezone.now()
        req.responded_by = request.user
        req.save(update_fields=["status", "responded_at", "responded_by"])

    return redirect("students:join_class")
