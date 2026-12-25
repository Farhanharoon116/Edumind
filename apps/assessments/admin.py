from django.contrib import admin
from apps.assessments.models import Assignment, AssignmentSubmission, Quiz, QuizQuestion, QuizAttempt

admin.site.register(Assignment)
admin.site.register(AssignmentSubmission)
admin.site.register(Quiz)
admin.site.register(QuizQuestion)
admin.site.register(QuizAttempt)
