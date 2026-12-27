from django.urls import path
from apps.students import views

app_name = "students"

urlpatterns = [
    path("dashboard/", views.student_dashboard_view, name="dashboard"),
    path("attendance/", views.student_attendance_view, name="attendance"),
    path("join-class/", views.join_class_view, name="join_class"),
    path("enrollment-requests/<int:pk>/<str:decision>/", views.respond_invitation_view, name="respond_invitation"),
]
