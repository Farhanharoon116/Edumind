from django.urls import path
from apps.assessments import views

app_name = "assessments"

urlpatterns = [
    path("manage/", views.manage_assignments_view, name="manage_assignments"),
    path("submissions/<int:pk>/grade/", views.grade_submission_view, name="grade_submission"),
    path("my-assignments/", views.student_assignments_view, name="student_assignments"),
    path("quizzes/", views.quiz_list_view, name="quiz_list"),
    path("quizzes/<int:pk>/take/", views.take_quiz_view, name="take_quiz"),
]
