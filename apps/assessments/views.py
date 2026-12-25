from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import render, redirect, get_object_or_404

from apps.accounts.decorators import role_required
from apps.academics.models import Subject
from apps.assessments.forms import AssignmentForm
from apps.assessments.models import Assignment, AssignmentSubmission, Quiz, QuizAttempt


@role_required("teacher", "admin")
def manage_assignments_view(request):
    subjects = Subject.objects.all() if request.user.is_superuser else Subject.objects.filter(
        teacher=getattr(request.user, "teacher_profile", None)
    )
    assignments = Assignment.objects.filter(subject__in=subjects).select_related("subject")
    submissions = AssignmentSubmission.objects.filter(
        assignment__subject__in=subjects
    ).select_related("assignment", "student__user")

    form = AssignmentForm(request.POST or None)
    form.fields["subject"].queryset = subjects
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Assignment created.")
        return redirect("assessments:manage_assignments")

    return render(
        request,
        "assessments/manage_assignments.html",
        {"assignments": assignments, "submissions": submissions, "form": form},
    )


@role_required("teacher", "admin")
def grade_submission_view(request, pk):
    submission = get_object_or_404(AssignmentSubmission, pk=pk)
    if not request.user.is_superuser:
        if submission.assignment.subject.teacher != getattr(request.user, "teacher_profile", None):
            messages.error(request, "You are not authorized to grade this submission.")
            return redirect("assessments:manage_assignments")

    if request.method == "POST":
        raw_score = request.POST.get("score", "").strip()
        feedback = request.POST.get("feedback", "").strip()
        try:
            score = float(raw_score)
            if score < 0 or score > submission.assignment.max_score:
                raise ValueError("Out of range")
            submission.score = score
            submission.feedback = feedback
            submission.save()
            messages.success(request, "Grade saved.")
        except ValueError:
            messages.error(request, f"Score must be between 0 and {submission.assignment.max_score}.")
    return redirect("assessments:manage_assignments")


@role_required("student")
def student_assignments_view(request):
    student = request.user.student_profile
    enrolled_subjects = Subject.objects.filter(enrollments__student=student).distinct()
    assignments = Assignment.objects.filter(subject__in=enrolled_subjects).select_related("subject")
    submissions_map = {
        s.assignment_id: s
        for s in AssignmentSubmission.objects.filter(student=student, assignment__in=assignments)
    }

    if request.method == "POST":
        assignment_id = request.POST.get("assignment_id")
        text = request.POST.get("submission_text", "").strip()
        assignment = get_object_or_404(Assignment, pk=assignment_id, subject__in=enrolled_subjects)
        AssignmentSubmission.objects.update_or_create(
            assignment=assignment,
            student=student,
            defaults={"submission_text": text},
        )
        messages.success(request, f"Submitted '{assignment.title}'.")
        return redirect("assessments:student_assignments")

    items = [{"assignment": a, "submission": submissions_map.get(a.id)} for a in assignments]
    return render(request, "assessments/student_assignments.html", {"items": items})


@login_required
def quiz_list_view(request):
    quizzes = Quiz.objects.select_related("subject").prefetch_related("questions")
    attempts_map = {}
    if request.user.is_student and hasattr(request.user, "student_profile"):
        for att in QuizAttempt.objects.filter(student=request.user.student_profile):
            attempts_map.setdefault(att.quiz_id, att)
    items = [{"quiz": q, "latest_attempt": attempts_map.get(q.id)} for q in quizzes]
    return render(request, "assessments/quiz_list.html", {"items": items})


@role_required("student")
def take_quiz_view(request, pk):
    quiz = get_object_or_404(Quiz.objects.prefetch_related("questions"), pk=pk)
    questions = list(quiz.questions.all())
    if request.method == "POST" and questions:
        answers = {}
        correct = 0
        for q in questions:
            chosen = request.POST.get(f"q_{q.id}")
            if chosen is not None and chosen.isdigit():
                idx = int(chosen)
                answers[str(q.id)] = idx
                if idx == q.correct_index:
                    correct += 1
        score_pct = round((correct / len(questions)) * 100.0, 2)
        attempt = QuizAttempt.objects.create(
            quiz=quiz,
            student=request.user.student_profile,
            answers=answers,
            score_pct=score_pct,
        )
        messages.success(request, f"Quiz submitted! Score: {correct}/{len(questions)} ({score_pct}%).")
        return render(
            request,
            "assessments/quiz_result.html",
            {"quiz": quiz, "attempt": attempt, "questions": questions, "correct": correct},
        )
    return render(request, "assessments/take_quiz.html", {"quiz": quiz, "questions": questions})
