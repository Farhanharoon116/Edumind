from django.conf import settings
from django.core.validators import MinValueValidator, MaxValueValidator
from django.db import models


class Assignment(models.Model):
    subject = models.ForeignKey(
        "academics.Subject", on_delete=models.CASCADE, related_name="assignments"
    )
    title = models.CharField(max_length=150)
    description = models.TextField(blank=True)
    due_date = models.DateField()
    max_score = models.FloatField(default=100.0, validators=[MinValueValidator(1.0)])
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-due_date"]

    def __str__(self) -> str:
        return f"{self.subject.code} — {self.title}"


class AssignmentSubmission(models.Model):
    assignment = models.ForeignKey(
        Assignment, on_delete=models.CASCADE, related_name="submissions"
    )
    student = models.ForeignKey(
        "students.StudentProfile",
        on_delete=models.CASCADE,
        related_name="assignment_submissions",
    )
    submission_text = models.TextField(blank=True)
    score = models.FloatField(
        null=True, blank=True, validators=[MinValueValidator(0.0), MaxValueValidator(100.0)]
    )
    feedback = models.TextField(blank=True)
    submitted_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["assignment", "student"],
                name="unique_assignment_submission",
            )
        ]

    @property
    def percentage(self) -> float | None:
        if self.score is None or not self.assignment.max_score:
            return None
        return round((self.score / self.assignment.max_score) * 100.0, 2)

    def __str__(self) -> str:
        return f"{self.student.roll_number} -> {self.assignment.title}"


class Quiz(models.Model):
    subject = models.ForeignKey(
        "academics.Subject", on_delete=models.CASCADE, related_name="quizzes"
    )
    title = models.CharField(max_length=150)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True
    )
    is_ai_generated = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.subject.code} — {self.title}"


class QuizQuestion(models.Model):
    quiz = models.ForeignKey(Quiz, on_delete=models.CASCADE, related_name="questions")
    prompt = models.TextField()
    options = models.JSONField(default=list, help_text="List of 4 option strings")
    correct_index = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(3)]
    )
    explanation = models.TextField(blank=True)

    def __str__(self) -> str:
        return self.prompt[:60]


class QuizAttempt(models.Model):
    quiz = models.ForeignKey(Quiz, on_delete=models.CASCADE, related_name="attempts")
    student = models.ForeignKey(
        "students.StudentProfile",
        on_delete=models.CASCADE,
        related_name="quiz_attempts",
    )
    answers = models.JSONField(default=dict)
    score_pct = models.FloatField(
        default=0.0, validators=[MinValueValidator(0.0), MaxValueValidator(100.0)]
    )
    attempted_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-attempted_at"]

    def __str__(self) -> str:
        return f"{self.student.roll_number} | {self.quiz.title}: {self.score_pct}%"
