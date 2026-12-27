from django.contrib import admin
from apps.academics.models import (
    Subject,
    Enrollment,
    EnrollmentRequest,
    Notification,
    ClassSchedule,
    Attendance,
    AcademicRecord,
    ExamResult,
)

admin.site.register(Subject)
admin.site.register(Enrollment)
admin.site.register(EnrollmentRequest)
admin.site.register(Notification)
admin.site.register(ClassSchedule)
admin.site.register(Attendance)
admin.site.register(AcademicRecord)
admin.site.register(ExamResult)
