from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db import IntegrityError, transaction
from django.shortcuts import render, redirect, get_object_or_404
from django.utils import timezone

from apps.accounts.decorators import role_required
from apps.accounts.models import User
from apps.academics.forms import SubjectForm, AcademicRecordForm, ClassScheduleForm
from apps.academics.models import (
    Subject,
    AcademicRecord,
    Attendance,
    ClassSchedule,
    Enrollment,
    EnrollmentRequest,
    Notification,
)
from apps.students.models import StudentProfile


def _teacher_subjects(user):
    if user.is_superuser:
        return Subject.objects.all()
    if hasattr(user, "teacher_profile"):
        return Subject.objects.filter(teacher=user.teacher_profile)
    return Subject.objects.none()


@role_required("teacher", "admin")
def manage_subjects_view(request):
    """Manage teacher's classes, join codes, enrolled students, and enrollment requests.

    Privacy rule: Teachers NEVER receive the full platform student directory.
    """
    subjects = _teacher_subjects(request.user).prefetch_related(
        "enrollments__student__user",
        "enrollment_requests__student__user",
    )
    pending_requests = EnrollmentRequest.objects.filter(
        subject__in=subjects,
        origin=EnrollmentRequest.ORIGIN_JOIN_CODE,
        status=EnrollmentRequest.STATUS_PENDING,
    ).select_related("subject", "student__user")
    sent_invitations = EnrollmentRequest.objects.filter(
        subject__in=subjects,
        origin=EnrollmentRequest.ORIGIN_TEACHER_INVITE,
    ).select_related("subject", "student__user")[:20]

    form = SubjectForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        subject = form.save(commit=False)
        if hasattr(request.user, "teacher_profile"):
            subject.teacher = request.user.teacher_profile
        try:
            subject.save()
            messages.success(
                request,
                f"Class '{subject.code}' created with join code {subject.join_code}.",
            )
            return redirect("academics:manage_subjects")
        except IntegrityError:
            form.add_error("code", "A subject with this code already exists.")

    return render(
        request,
        "academics/subjects.html",
        {
            "subjects": subjects,
            "pending_requests": pending_requests,
            "sent_invitations": sent_invitations,
            "form": form,
        },
    )


@role_required("teacher", "admin")
def regenerate_join_code_view(request, subject_id):
    subjects = _teacher_subjects(request.user)
    subject = get_object_or_404(subjects, pk=subject_id)
    if request.method == "POST":
        new_code = subject.regenerate_join_code()
        messages.success(request, f"New join code generated for {subject.code}: {new_code}")
    return redirect("academics:manage_subjects")


@role_required("teacher", "admin")
def toggle_join_code_view(request, subject_id):
    subjects = _teacher_subjects(request.user)
    subject = get_object_or_404(subjects, pk=subject_id)
    if request.method == "POST":
        subject.join_code_active = not subject.join_code_active
        subject.join_code_updated_at = timezone.now()
        subject.save(update_fields=["join_code_active", "join_code_updated_at"])
        state = "activated" if subject.join_code_active else "deactivated"
        messages.info(request, f"Join code for {subject.code} has been {state}.")
    return redirect("academics:manage_subjects")


@role_required("teacher", "admin")
def invite_student_view(request, subject_id):
    """Send an enrollment invitation by exact student username (requires student approval)."""
    subjects = _teacher_subjects(request.user)
    subject = get_object_or_404(subjects, pk=subject_id)
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        if not username:
            messages.error(request, "Please enter the student's exact username.")
            return redirect("academics:manage_subjects")

        user = User.objects.filter(username__iexact=username, role=User.ROLE_STUDENT).first()
        if not user or not hasattr(user, "student_profile"):
            messages.error(request, "No student account matches that username.")
            return redirect("academics:manage_subjects")

        student = user.student_profile
        if Enrollment.objects.filter(student=student, subject=subject).exists():
            messages.info(request, f"@{user.username} is already enrolled in {subject.code}.")
            return redirect("academics:manage_subjects")

        if EnrollmentRequest.objects.filter(
            student=student, subject=subject, status=EnrollmentRequest.STATUS_PENDING
        ).exists():
            messages.warning(
                request,
                f"A pending request or invitation already exists for @{user.username} in {subject.code}.",
            )
            return redirect("academics:manage_subjects")

        EnrollmentRequest.objects.create(
            subject=subject,
            student=student,
            initiated_by=request.user,
            origin=EnrollmentRequest.ORIGIN_TEACHER_INVITE,
            status=EnrollmentRequest.STATUS_PENDING,
        )
        Notification.objects.create(
            recipient=user,
            title=f"Class Invitation: {subject.code}",
            message=f"You have been invited to join {subject.code} — {subject.title}.",
            link="/students/join-class/",
        )
        messages.success(
            request,
            f"Invitation sent to @{user.username} for {subject.code}. Waiting for student approval.",
        )
    return redirect("academics:manage_subjects")


@role_required("teacher", "admin")
def respond_enrollment_request_view(request, pk, decision):
    """Teacher approves or rejects a student's join-code enrollment request."""
    subjects = _teacher_subjects(request.user)
    req = get_object_or_404(
        EnrollmentRequest,
        pk=pk,
        subject__in=subjects,
        origin=EnrollmentRequest.ORIGIN_JOIN_CODE,
    )
    if request.method != "POST":
        return redirect("academics:manage_subjects")
    if req.status != EnrollmentRequest.STATUS_PENDING:
        messages.info(request, "This request has already been processed.")
        return redirect("academics:manage_subjects")

    with transaction.atomic():
        if decision == "approve":
            Enrollment.objects.get_or_create(
                student=req.student,
                subject=req.subject,
                defaults={"semester": req.student.semester},
            )
            req.status = EnrollmentRequest.STATUS_APPROVED
            notif_title = f"Enrollment Approved: {req.subject.code}"
            notif_msg = f"Your request to join {req.subject.code} — {req.subject.title} was approved."
            messages.success(
                request, f"Approved {req.student.full_name} for {req.subject.code}."
            )
        elif decision == "reject":
            req.status = EnrollmentRequest.STATUS_REJECTED
            notif_title = f"Enrollment Declined: {req.subject.code}"
            notif_msg = f"Your request to join {req.subject.code} — {req.subject.title} was declined."
            messages.info(
                request, f"Rejected request from {req.student.full_name} for {req.subject.code}."
            )
        else:
            messages.error(request, "Invalid action.")
            return redirect("academics:manage_subjects")

        req.responded_at = timezone.now()
        req.responded_by = request.user
        req.save(update_fields=["status", "responded_at", "responded_by"])
        Notification.objects.create(
            recipient=req.student.user,
            title=notif_title,
            message=notif_msg,
            link="/students/join-class/",
        )
    return redirect("academics:manage_subjects")


@role_required("teacher", "admin")
def unenroll_student_view(request, pk):
    subjects = _teacher_subjects(request.user)
    enrollment = get_object_or_404(Enrollment, pk=pk, subject__in=subjects)
    if request.method == "POST":
        name = enrollment.student.full_name
        code = enrollment.subject.code
        enrollment.delete()
        messages.info(request, f"Removed {name} from {code}.")
    return redirect("academics:manage_subjects")


@role_required("teacher", "admin")
def manage_records_view(request):
    subjects = _teacher_subjects(request.user)
    selected_subject_id = request.GET.get("subject", "").strip()
    records = AcademicRecord.objects.filter(subject__in=subjects).select_related("student__user", "subject")

    selected_subject = None
    if selected_subject_id.isdigit():
        selected_subject = subjects.filter(pk=int(selected_subject_id)).first()
        if selected_subject:
            records = records.filter(subject=selected_subject)

    # Privacy rule: Only allow selecting students enrolled in this teacher's classes
    enrolled_students = StudentProfile.objects.filter(
        enrollments__subject__in=subjects
    ).select_related("user").distinct()
    form = AcademicRecordForm(request.POST or None)
    form.fields["subject"].queryset = subjects
    form.fields["student"].queryset = (
        StudentProfile.objects.select_related("user").all()
        if request.user.is_superuser
        else enrolled_students
    )

    if request.method == "POST" and form.is_valid():
        subject = form.cleaned_data["subject"]
        student = form.cleaned_data["student"]
        term = form.cleaned_data["term"]
        if not request.user.is_superuser and not Enrollment.objects.filter(
            student=student, subject=subject
        ).exists():
            messages.error(request, "You can only manage records for students enrolled in your class.")
            return redirect("academics:manage_records")
        record, created = AcademicRecord.objects.update_or_create(
            student=student,
            subject=subject,
            term=term,
            defaults={
                "g1_score": form.cleaned_data["g1_score"],
                "g2_score": form.cleaned_data["g2_score"],
                "g3_score": form.cleaned_data["g3_score"],
            },
        )
        verb = "created" if created else "updated"
        messages.success(request, f"Academic record {verb} for {student.full_name} ({subject.code}).")
        return redirect("academics:manage_records")

    return render(
        request,
        "academics/records.html",
        {
            "records": records,
            "form": form,
            "subjects": subjects,
            "selected_subject": selected_subject,
        },
    )


@role_required("teacher", "admin")
def edit_record_view(request, pk):
    subjects = _teacher_subjects(request.user)
    record = get_object_or_404(AcademicRecord, pk=pk, subject__in=subjects)
    enrolled_students = StudentProfile.objects.filter(
        enrollments__subject__in=subjects
    ).distinct()
    form = AcademicRecordForm(request.POST or None, instance=record)
    form.fields["subject"].queryset = subjects
    form.fields["student"].queryset = (
        StudentProfile.objects.all() if request.user.is_superuser else enrolled_students
    )
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Academic record updated successfully.")
        return redirect("academics:manage_records")
    return render(request, "academics/record_edit.html", {"form": form, "record": record})


@role_required("teacher", "admin")
def manage_attendance_view(request):
    """Odoo-style attendance: select a class, mark TODAY's roll-call for all enrolled students."""
    subjects = _teacher_subjects(request.user)
    now = timezone.localtime(timezone.now())
    today = now.date()

    schedules = list(ClassSchedule.objects.filter(subject__in=subjects).select_related("subject"))
    schedule_form = ClassScheduleForm()
    schedule_form.fields["subject"].queryset = subjects

    selected_subject_id = (request.GET.get("subject") or request.POST.get("subject_id") or "").strip()
    selected_subject = None
    if selected_subject_id.isdigit():
        selected_subject = subjects.filter(pk=int(selected_subject_id)).first()

    if request.method == "POST" and request.POST.get("action") == "mark_attendance":
        if not selected_subject:
            messages.error(request, "Please select a class before marking attendance.")
            return redirect("academics:manage_attendance")

        enrolled_students = StudentProfile.objects.filter(
            enrollments__subject=selected_subject
        ).distinct()
        valid_statuses = {
            Attendance.STATUS_PRESENT,
            Attendance.STATUS_ABSENT,
            Attendance.STATUS_LATE,
        }
        saved_count = 0
        for st in enrolled_students:
            chosen = request.POST.get(f"status_{st.id}", "").strip()
            if chosen in valid_statuses:
                Attendance.objects.update_or_create(
                    student=st,
                    subject=selected_subject,
                    date=today,
                    defaults={"status": chosen},
                )
                saved_count += 1
        if saved_count:
            messages.success(
                request,
                f"Saved today's attendance ({today}) for {saved_count} student(s) in {selected_subject.code}.",
            )
        else:
            messages.warning(request, "No enrolled students found for this class.")
        return redirect(f"/academics/attendance/?subject={selected_subject.id}")

    today_schedules = []
    for sched in schedules:
        sched.is_today_flag = sched.is_today(now)
        sched.is_live_flag = sched.is_live_now(now)
        if sched.is_today_flag:
            today_schedules.append(sched)

    selected_subject_live = False
    selected_subject_today_slots = []
    roll_call_rows = []
    if selected_subject:
        selected_subject_today_slots = [s for s in today_schedules if s.subject_id == selected_subject.id]
        selected_subject_live = any(s.is_live_flag for s in selected_subject_today_slots)
        enrolled_students = (
            StudentProfile.objects.filter(enrollments__subject=selected_subject)
            .select_related("user")
            .distinct()
        )
        today_att_map = {
            a.student_id: a.status
            for a in Attendance.objects.filter(subject=selected_subject, date=today)
        }
        for st in enrolled_students:
            roll_call_rows.append(
                {
                    "student": st,
                    "status": today_att_map.get(st.id, Attendance.STATUS_PRESENT),
                    "already_marked": st.id in today_att_map,
                }
            )

    logs = Attendance.objects.filter(subject__in=subjects).select_related("student__user", "subject")
    if selected_subject:
        logs = logs.filter(subject=selected_subject)
    logs = logs[:40]

    return render(
        request,
        "academics/attendance.html",
        {
            "today": today,
            "now_display": now.strftime("%A, %b %d · %I:%M %p"),
            "subjects": subjects,
            "schedules": schedules,
            "today_schedules": today_schedules,
            "selected_subject": selected_subject,
            "selected_subject_live": selected_subject_live,
            "selected_subject_today_slots": selected_subject_today_slots,
            "roll_call_rows": roll_call_rows,
            "logs": logs,
            "schedule_form": schedule_form,
        },
    )


@role_required("teacher", "admin")
def create_schedule_view(request):
    subjects = _teacher_subjects(request.user)
    if request.method == "POST":
        form = ClassScheduleForm(request.POST)
        form.fields["subject"].queryset = subjects
        if form.is_valid():
            try:
                sched = form.save()
                messages.success(request, f"Schedule added: {sched}.")
            except IntegrityError:
                messages.error(request, "A schedule slot already exists for this subject, day, and start time.")
        else:
            errors = " ".join(str(e) for errs in form.errors.values() for e in errs)
            messages.error(request, f"Could not save schedule: {errors}")
    return redirect("academics:manage_attendance")


@role_required("teacher", "admin")
def delete_schedule_view(request, pk):
    subjects = _teacher_subjects(request.user)
    sched = get_object_or_404(ClassSchedule, pk=pk, subject__in=subjects)
    if request.method == "POST":
        label = str(sched)
        sched.delete()
        messages.info(request, f"Removed schedule: {label}.")
    return redirect("academics:manage_attendance")


@login_required
def mark_notifications_read_view(request):
    if request.method == "POST":
        Notification.objects.filter(recipient=request.user, is_read=False).update(is_read=True)
    return redirect(request.META.get("HTTP_REFERER") or "accounts:role_redirect")
