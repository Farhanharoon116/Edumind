from django.core.validators import MinValueValidator, MaxValueValidator
from django.db import models


class Subject(models.Model):
    code = models.CharField(max_length=20, unique=True)
    title = models.CharField(max_length=120)
    credit_hours = models.PositiveSmallIntegerField(
        default=3, validators=[MinValueValidator(1), MaxValueValidator(6)]
    )
    teacher = models.ForeignKey(
        "teachers.TeacherProfile",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="subjects",
    )

    class Meta:
        ordering = ["code"]

    def __str__(self) -> str:
        return f"{self.code} — {self.title}"


class Enrollment(models.Model):
    student = models.ForeignKey(
        "students.StudentProfile",
        on_delete=models.CASCADE,
        related_name="enrollments",
    )
    subject = models.ForeignKey(
        Subject, on_delete=models.CASCADE, related_name="enrollments"
    )
    semester = models.PositiveSmallIntegerField(
        default=1, validators=[MinValueValidator(1), MaxValueValidator(12)]
    )

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["student", "subject", "semester"],
                name="unique_student_subject_semester",
            )
        ]

    def __str__(self) -> str:
        return f"{self.student.roll_number} -> {self.subject.code} (Sem {self.semester})"


class Attendance(models.Model):
    STATUS_PRESENT = "present"
    STATUS_ABSENT = "absent"
    STATUS_LATE = "late"
    STATUS_CHOICES = [
        (STATUS_PRESENT, "Present"),
        (STATUS_ABSENT, "Absent"),
        (STATUS_LATE, "Late"),
    ]

    student = models.ForeignKey(
        "students.StudentProfile",
        on_delete=models.CASCADE,
        related_name="attendance_records",
    )
    subject = models.ForeignKey(
        Subject, on_delete=models.CASCADE, related_name="attendance_records"
    )
    date = models.DateField()
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default=STATUS_PRESENT)

    class Meta:
        ordering = ["-date"]
        constraints = [
            models.UniqueConstraint(
                fields=["student", "subject", "date"],
                name="unique_attendance_per_day",
            )
        ]

    def __str__(self) -> str:
        return f"{self.student.roll_number} | {self.subject.code} | {self.date}: {self.status}"


class AcademicRecord(models.Model):
    """Stores period/final grades (0-20 scale aligned with UCI ML model) and computed percentage."""

    student = models.ForeignKey(
        "students.StudentProfile",
        on_delete=models.CASCADE,
        related_name="academic_records",
    )
    subject = models.ForeignKey(
        Subject, on_delete=models.CASCADE, related_name="academic_records"
    )
    term = models.CharField(max_length=32, default="Fall 2026")
    g1_score = models.FloatField(
        default=10.0,
        validators=[MinValueValidator(0.0), MaxValueValidator(20.0)],
        help_text="Period 1 / Midterm grade (0-20 scale)",
    )
    g2_score = models.FloatField(
        default=10.0,
        validators=[MinValueValidator(0.0), MaxValueValidator(20.0)],
        help_text="Period 2 / Sessional grade (0-20 scale)",
    )
    g3_score = models.FloatField(
        null=True,
        blank=True,
        validators=[MinValueValidator(0.0), MaxValueValidator(20.0)],
        help_text="Final examination grade (0-20 scale)",
    )
    total_pct = models.FloatField(default=50.0, editable=False)
    letter_grade = models.CharField(max_length=2, default="C", editable=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["student", "subject", "term"],
                name="unique_academic_record_term",
            )
        ]

    @property
    def effective_score_20(self) -> float:
        if self.g3_score is not None:
            return float(self.g3_score)
        return round((self.g1_score + self.g2_score) / 2.0, 2)

    @property
    def is_at_risk(self) -> bool:
        return self.effective_score_20 < 10.0

    def compute_grade(self):
        pct = (self.effective_score_20 / 20.0) * 100.0
        self.total_pct = round(pct, 2)
        if pct >= 85:
            self.letter_grade = "A"
        elif pct >= 70:
            self.letter_grade = "B"
        elif pct >= 50:
            self.letter_grade = "C"
        elif pct >= 40:
            self.letter_grade = "D"
        else:
            self.letter_grade = "F"

    def save(self, *args, **kwargs):
        self.compute_grade()
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.student.roll_number} | {self.subject.code} ({self.term}): {self.effective_score_20}/20"


class ExamResult(models.Model):
    student = models.ForeignKey(
        "students.StudentProfile",
        on_delete=models.CASCADE,
        related_name="exam_results",
    )
    subject = models.ForeignKey(
        Subject, on_delete=models.CASCADE, related_name="exam_results"
    )
    exam_title = models.CharField(max_length=100)
    score = models.FloatField(validators=[MinValueValidator(0.0), MaxValueValidator(100.0)])
    max_score = models.FloatField(default=100.0, validators=[MinValueValidator(1.0)])
    exam_date = models.DateField()

    class Meta:
        ordering = ["-exam_date"]

    @property
    def percentage(self) -> float:
        return round((self.score / self.max_score) * 100.0, 2) if self.max_score else 0.0

    def __str__(self) -> str:
        return f"{self.student.roll_number} | {self.exam_title}: {self.score}/{self.max_score}"
