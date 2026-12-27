from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import render, redirect, get_object_or_404

from apps.accounts.decorators import role_required
from apps.academics.models import Subject
from apps.assessments.forms import AssignmentForm, QuizForm
from apps.assessments.models import Assignment, AssignmentSubmission, Quiz, QuizQuestion, QuizAttempt


def _teacher_subjects(user):
    if user.is_superuser:
        return Subject.objects.all()
    return Subject.objects.filter(teacher=getattr(user, "teacher_profile", None))


@role_required("teacher", "admin")
def manage_assignments_view(request):
    subjects = _teacher_subjects(request.user)
    selected_subject_id = request.GET.get("subject", "").strip()
    assignments = Assignment.objects.filter(subject__in=subjects).select_related("subject")
    submissions = AssignmentSubmission.objects.filter(
        assignment__subject__in=subjects
    ).select_related("assignment__subject", "student__user")

    selected_subject = None
    if selected_subject_id.isdigit():
        selected_subject = subjects.filter(pk=int(selected_subject_id)).first()
        if selected_subject:
            assignments = assignments.filter(subject=selected_subject)
            submissions = submissions.filter(assignment__subject=selected_subject)

    form = AssignmentForm(request.POST or None)
    form.fields["subject"].queryset = subjects
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Assignment created.")
        return redirect("assessments:manage_assignments")

    return render(
        request,
        "assessments/manage_assignments.html",
        {
            "assignments": assignments,
            "submissions": submissions,
            "form": form,
            "subjects": subjects,
            "selected_subject": selected_subject,
        },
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
    selected_subject_id = request.GET.get("subject", "").strip()
    assignments = Assignment.objects.filter(subject__in=enrolled_subjects).select_related("subject")

    selected_subject = None
    if selected_subject_id.isdigit():
        selected_subject = enrolled_subjects.filter(pk=int(selected_subject_id)).first()
        if selected_subject:
            assignments = assignments.filter(subject=selected_subject)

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
    return render(
        request,
        "assessments/student_assignments.html",
        {
            "items": items,
            "enrolled_subjects": enrolled_subjects,
            "selected_subject": selected_subject,
        },
    )


@login_required
def quiz_list_view(request):
    quizzes = Quiz.objects.select_related("subject").prefetch_related("questions", "attempts")
    attempts_map = {}
    quiz_form = None
    teacher_subjects = Subject.objects.none()

    if request.user.is_student and hasattr(request.user, "student_profile"):
        for att in QuizAttempt.objects.filter(student=request.user.student_profile):
            attempts_map.setdefault(att.quiz_id, att)
    elif request.user.is_teacher or request.user.is_superuser:
        teacher_subjects = _teacher_subjects(request.user)
        quizzes = quizzes.filter(subject__in=teacher_subjects)
        quiz_form = QuizForm()
        quiz_form.fields["subject"].queryset = teacher_subjects

    items = [{"quiz": q, "latest_attempt": attempts_map.get(q.id)} for q in quizzes]
    return render(
        request,
        "assessments/quiz_list.html",
        {"items": items, "quiz_form": quiz_form, "teacher_subjects": teacher_subjects},
    )


@role_required("teacher", "admin")
def create_quiz_view(request):
    subjects = _teacher_subjects(request.user)
    if request.method == "POST":
        form = QuizForm(request.POST)
        form.fields["subject"].queryset = subjects
        if form.is_valid():
            quiz = form.save(commit=False)
            quiz.created_by = request.user
            quiz.save()
            messages.success(request, f"Quiz '{quiz.title}' created. Now add questions below!")
            return redirect("assessments:manage_quiz", pk=quiz.id)
        errors = " ".join(str(e) for errs in form.errors.values() for e in errs)
        messages.error(request, f"Could not create quiz: {errors}")
    return redirect("assessments:quiz_list")


@role_required("teacher", "admin")
def manage_quiz_view(request, pk):
    subjects = _teacher_subjects(request.user)
    quiz = get_object_or_404(Quiz.objects.select_related("subject").prefetch_related("questions", "attempts"), pk=pk, subject__in=subjects)

    if request.method == "POST":
        prompt = request.POST.get("prompt", "").strip()
        options = [
            request.POST.get("opt_0", "").strip(),
            request.POST.get("opt_1", "").strip(),
            request.POST.get("opt_2", "").strip(),
            request.POST.get("opt_3", "").strip(),
        ]
        correct_raw = request.POST.get("correct_index", "0").strip()
        explanation = request.POST.get("explanation", "").strip()

        if not prompt or any(not o for o in options) or correct_raw not in {"0", "1", "2", "3"}:
            messages.error(request, "Please fill the question prompt, all 4 options, and select the correct option.")
        else:
            QuizQuestion.objects.create(
                quiz=quiz,
                prompt=prompt,
                options=options,
                correct_index=int(correct_raw),
                explanation=explanation,
            )
            messages.success(request, "Question added to quiz.")
            return redirect("assessments:manage_quiz", pk=quiz.id)

    return render(request, "assessments/manage_quiz.html", {"quiz": quiz, "questions": quiz.questions.all()})


@role_required("teacher", "admin")
def delete_question_view(request, pk):
    subjects = _teacher_subjects(request.user)
    question = get_object_or_404(QuizQuestion, pk=pk, quiz__subject__in=subjects)
    quiz_id = question.quiz_id
    if request.method == "POST":
        question.delete()
        messages.info(request, "Question removed.")
    return redirect("assessments:manage_quiz", pk=quiz_id)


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
