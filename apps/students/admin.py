from django.contrib import admin
from apps.students.models import StudentProfile


@admin.register(StudentProfile)
class StudentProfileAdmin(admin.ModelAdmin):
    list_display = ("roll_number", "user", "program", "semester", "study_hours_per_week")
    search_fields = ("roll_number", "user__username", "user__first_name", "user__last_name")
