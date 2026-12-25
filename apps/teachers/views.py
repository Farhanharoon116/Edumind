import json
from django.db.models import Q
from django.shortcuts import render

from apps.accounts.decorators import role_required
from apps.academics.models import Subject, AcademicRecord, Attendance
from apps.assessments.models import Assignment
from apps.students.models import StudentProfile


@role_required("teacher", "admin")
def teacher_dashboard_view(request):
    query = request.GET.get("q", "").strip()
    if request.user.is_superuser:
        subjects = Subject.objects.all()
    else:
        subjects = Subject.objects.filter(teacher=getattr(request.user, "teacher_profile", None))

    records_qs = AcademicRecord.objects.filter(subject__in=subjects).select_related("student__user", "subject")
    student_ids = set(records_qs.values_list("student_id", flat=True))

    students_qs = StudentProfile.objects.filter(
        Q(id__in=student_ids) | Q(enrollments__subject__in=subjects)
    ).select_related("user").distinct()
    if not subjects.exists():
        students_qs = StudentProfile.objects.select_related("user").all()

    if query:
        students_qs = students_qs.filter(
            Q(roll_number__icontains=query)
            | Q(user__first_name__icontains=query)
            | Q(user__last_name__icontains=query)
            | Q(user__username__icontains=query)
        )

    student_summaries = []
    at_risk_students = []
    for st in students_qs:
        st_records = [r for r in records_qs if r.student_id == st.id]
        avg_score = round(sum(r.effective_score_20 for r in st_records) / len(st_records), 2) if st_records else None
        att_qs = Attendance.objects.filter(student=st, subject__in=subjects)
        total_att = att_qs.count()
        present_att = att_qs.filter(status__in=[Attendance.STATUS_PRESENT, Attendance.STATUS_LATE]).count()
        att_pct = round((present_att / total_att) * 100.0, 1) if total_att else None
        is_at_risk = (avg_score is not None and avg_score < 10.0) or (att_pct is not None and att_pct < 75.0)
        summary = {
            "student": st,
            "avg_score": avg_score,
            "records_count": len(st_records),
            "attendance_pct": att_pct,
            "is_at_risk": is_at_risk,
        }
        student_summaries.append(summary)
        if is_at_risk:
            at_risk_students.append(summary)

    # Subject average chart
    subject_labels = []
    subject_avgs = []
    for subj in subjects:
        s_recs = [r.effective_score_20 for r in records_qs if r.subject_id == subj.id]
        subject_labels.append(subj.code)
        subject_avgs.append(round(sum(s_recs) / len(s_recs), 2) if s_recs else 0.0)

    context = {
        "subjects": subjects,
        "student_summaries": student_summaries,
        "at_risk_students": at_risk_students,
        "total_students": len(student_summaries),
        "total_assignments": Assignment.objects.filter(subject__in=subjects).count(),
        "total_records": records_qs.count(),
        "query": query,
        "subject_labels_json": json.dumps(subject_labels),
        "subject_avgs_json": json.dumps(subject_avgs),
    }
    return render(request, "teachers/dashboard.html", context)
