import secrets

from django.conf import settings
from django.core.validators import MinValueValidator, MaxValueValidator
from django.db import models
from django.utils import timezone


_JOIN_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def generate_unique_join_code(length: int = 8) -> str:
    """Generate a cryptographically random, unambiguous, unique class join code."""
    for _ in range(20):
        code = "".join(secrets.choice(_JOIN_CODE_ALPHABET) for _ in range(length))
        if not Subject.objects.filter(join_code=code).exists():
            return code
    return secrets.token_hex(6).upper()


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
    join_code = models.CharField(max_length=16, unique=True, blank=True, null=True)
    join_code_active = models.BooleanField(default=True)
    join_code_updated_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["code"]

    def regenerate_join_code(self, save: bool = True) -> str:
        self.join_code = generate_unique_join_code()
        self.join_code_active = True
        self.join_code_updated_at = timezone.now()
        if save:
            self.save(update_fields=["join_code", "join_code_active", "join_code_updated_at"])
        return self.join_code

    def save(self, *args, **kwargs):
        if not self.join_code:
            self.join_code = generate_unique_join_code()
            self.join_code_updated_at = timezone.now()
        super().save(*args, **kwargs)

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


class EnrollmentRequest(models.Model):
    ORIGIN_JOIN_CODE = "join_code"
    ORIGIN_TEACHER_INVITE = "teacher_invite"
    ORIGIN_CHOICES = [
        (ORIGIN_JOIN_CODE, "Join Code Request"),
        (ORIGIN_TEACHER_INVITE, "Teacher Invitation"),
    ]

    STATUS_PENDING = "pending"
    STATUS_APPROVED = "approved"
    STATUS_REJECTED = "rejected"
    STATUS_CANCELLED = "cancelled"
    STATUS_CHOICES = [
        (STATUS_PENDING, "Pending"),
        (STATUS_APPROVED, "Approved"),
        (STATUS_REJECTED, "Rejected"),
        (STATUS_CANCELLED, "Cancelled"),
    ]

    subject = models.ForeignKey(
        Subject, on_delete=models.CASCADE, related_name="enrollment_requests"
    )
    student = models.ForeignKey(
        "students.StudentProfile",
        on_delete=models.CASCADE,
        related_name="enrollment_requests",
    )
    initiated_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        related_name="initiated_enrollment_requests",
    )
    origin = models.CharField(max_length=20, choices=ORIGIN_CHOICES)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default=STATUS_PENDING)
    created_at = models.DateTimeField(auto_now_add=True)
    responded_at = models.DateTimeField(null=True, blank=True)
    responded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="responded_enrollment_requests",
    )

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["subject", "status"], name="idx_enr_req_subj_status"),
            models.Index(fields=["student", "status"], name="idx_enr_req_stud_status"),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["student", "subject"],
                condition=models.Q(status="pending"),
                name="unique_pending_enrollment_request",
            )
        ]

    def __str__(self) -> str:
        return f"{self.student.roll_number} -> {self.subject.code} ({self.origin}, {self.status})"


class Notification(models.Model):
    recipient = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="notifications",
    )
    title = models.CharField(max_length=120)
    message = models.TextField()
    link = models.CharField(max_length=200, blank=True)
    is_read = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.recipient.username}: {self.title}"


class ClassSchedule(models.Model):
    DAY_CHOICES = [
        (0, "Monday"),
        (1, "Tuesday"),
        (2, "Wednesday"),
        (3, "Thursday"),
        (4, "Friday"),
        (5, "Saturday"),
        (6, "Sunday"),
    ]

    subject = models.ForeignKey(
        Subject, on_delete=models.CASCADE, related_name="schedules"
    )
    day_of_week = models.PositiveSmallIntegerField(choices=DAY_CHOICES)
    start_time = models.TimeField()
    end_time = models.TimeField()
    room = models.CharField(max_length=40, blank=True)

    class Meta:
        ordering = ["day_of_week", "start_time"]
        constraints = [
            models.UniqueConstraint(
                fields=["subject", "day_of_week", "start_time"],
                name="unique_subject_schedule_slot",
            )
        ]

    def clean(self):
        from django.core.exceptions import ValidationError

        if self.start_time and self.end_time and self.end_time <= self.start_time:
            raise ValidationError("End time must be after start time.")

    def is_today(self, now=None) -> bool:
        from django.utils import timezone

        now = timezone.localtime(now or timezone.now())
        return self.day_of_week == now.weekday()

    def is_live_now(self, now=None) -> bool:
        from django.utils import timezone

        now = timezone.localtime(now or timezone.now())
        return self.day_of_week == now.weekday() and self.start_time <= now.time() <= self.end_time

    def __str__(self) -> str:
        return f"{self.subject.code} · {self.get_day_of_week_display()} {self.start_time.strftime('%H:%M')}–{self.end_time.strftime('%H:%M')}"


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
