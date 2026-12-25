from django.contrib import admin
from apps.teachers.models import TeacherProfile


@admin.register(TeacherProfile)
class TeacherProfileAdmin(admin.ModelAdmin):
    list_display = ("employee_id", "user", "department", "designation")
    search_fields = ("employee_id", "user__username", "department")
