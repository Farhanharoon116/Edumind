from django.conf import settings
from django.db import models
from django.core.validators import MinValueValidator, MaxValueValidator


class StudentProfile(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="student_profile",
    )
    roll_number = models.CharField(max_length=32, unique=True)
    program = models.CharField(max_length=100, default="BS AI & Data Science")
    semester = models.PositiveSmallIntegerField(
        default=1, validators=[MinValueValidator(1), MaxValueValidator(12)]
    )
    enrollment_year = models.PositiveSmallIntegerField(default=2026)
    study_hours_per_week = models.FloatField(
        default=6.0, validators=[MinValueValidator(0.0), MaxValueValidator(100.0)]
    )
    age = models.PositiveSmallIntegerField(
        default=18, validators=[MinValueValidator(15), MaxValueValidator(30)]
    )
    past_failures = models.PositiveSmallIntegerField(
        default=0, validators=[MinValueValidator(0), MaxValueValidator(4)]
    )

    class Meta:
        ordering = ["roll_number"]

    @property
    def full_name(self) -> str:
        return self.user.get_full_name() or self.user.username

    def __str__(self) -> str:
        return f"{self.full_name} ({self.roll_number})"
