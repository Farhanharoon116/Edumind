from django.contrib import messages
from django.db import IntegrityError
from django.shortcuts import render, redirect, get_object_or_404

from apps.accounts.decorators import role_required
from apps.academics.forms import SubjectForm, AcademicRecordForm, AttendanceForm
from apps.academics.models import Subject, AcademicRecord, Attendance, Enrollment


def _teacher_subjects(user):
    if user.is_superuser:
        return Subject.objects.all()
    if hasattr(user, "teacher_profile"):
        return Subject.objects.filter(teacher=user.teacher_profile)
    return Subject.objects.none()


@role_required("teacher", "admin")
def manage_subjects_view(request):
    subjects = _teacher_subjects(request.user)
    form = SubjectForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        subject = form.save(commit=False)
        if hasattr(request.user, "teacher_profile"):
            subject.teacher = request.user.teacher_profile
        try:
            subject.save()
            messages.success(request, f"Subject '{subject.code}' added.")
            return redirect("academics:manage_subjects")
        except IntegrityError:
            form.add_error("code", "A subject with this code already exists.")
    return render(request, "academics/subjects.html", {"subjects": subjects, "form": form})


@role_required("teacher", "admin")
def manage_records_view(request):
    subjects = _teacher_subjects(request.user)
    records = AcademicRecord.objects.filter(subject__in=subjects).select_related("student__user", "subject")

    form = AcademicRecordForm(request.POST or None)
    form.fields["subject"].queryset = subjects

    if request.method == "POST" and form.is_valid():
        subject = form.cleaned_data["subject"]
        student = form.cleaned_data["student"]
        term = form.cleaned_data["term"]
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
        Enrollment.objects.get_or_create(
            student=student, subject=subject, defaults={"semester": student.semester}
        )
        verb = "created" if created else "updated"
        messages.success(request, f"Academic record {verb} for {student.full_name} ({subject.code}).")
        return redirect("academics:manage_records")

    return render(request, "academics/records.html", {"records": records, "form": form})


@role_required("teacher", "admin")
def edit_record_view(request, pk):
    subjects = _teacher_subjects(request.user)
    record = get_object_or_404(AcademicRecord, pk=pk, subject__in=subjects)
    form = AcademicRecordForm(request.POST or None, instance=record)
    form.fields["subject"].queryset = subjects
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Academic record updated successfully.")
        return redirect("academics:manage_records")
    return render(request, "academics/record_edit.html", {"form": form, "record": record})


@role_required("teacher", "admin")
def manage_attendance_view(request):
    subjects = _teacher_subjects(request.user)
    logs = Attendance.objects.filter(subject__in=subjects).select_related("student__user", "subject")[:50]
    form = AttendanceForm(request.POST or None)
    form.fields["subject"].queryset = subjects

    if request.method == "POST" and form.is_valid():
        Attendance.objects.update_or_create(
            student=form.cleaned_data["student"],
            subject=form.cleaned_data["subject"],
            date=form.cleaned_data["date"],
            defaults={"status": form.cleaned_data["status"]},
        )
        messages.success(request, "Attendance recorded.")
        return redirect("academics:manage_attendance")

    return render(request, "academics/attendance.html", {"logs": logs, "form": form})
