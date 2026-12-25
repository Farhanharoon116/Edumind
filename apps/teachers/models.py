from django.conf import settings
from django.db import models


class TeacherProfile(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="teacher_profile",
    )
    employee_id = models.CharField(max_length=32, unique=True)
    department = models.CharField(max_length=100, default="Computer Science & AI")
    designation = models.CharField(max_length=100, default="Lecturer")

    class Meta:
        ordering = ["employee_id"]

    @property
    def full_name(self) -> str:
        return self.user.get_full_name() or self.user.username

    def __str__(self) -> str:
        return f"{self.full_name} ({self.employee_id})"
