from django.contrib import admin
from apps.academics.models import Subject, Enrollment, Attendance, AcademicRecord, ExamResult

admin.site.register(Subject)
admin.site.register(Enrollment)
admin.site.register(Attendance)
admin.site.register(AcademicRecord)
admin.site.register(ExamResult)
