from django.urls import path
from apps.academics import views

app_name = "academics"

urlpatterns = [
    path("subjects/", views.manage_subjects_view, name="manage_subjects"),
    path("subjects/<int:subject_id>/regenerate-code/", views.regenerate_join_code_view, name="regenerate_join_code"),
    path("subjects/<int:subject_id>/toggle-code/", views.toggle_join_code_view, name="toggle_join_code"),
    path("subjects/<int:subject_id>/invite/", views.invite_student_view, name="invite_student"),
    path("requests/<int:pk>/<str:decision>/", views.respond_enrollment_request_view, name="respond_enrollment_request"),
    path("enrollments/<int:pk>/delete/", views.unenroll_student_view, name="unenroll_student"),
    path("records/", views.manage_records_view, name="manage_records"),
    path("records/<int:pk>/edit/", views.edit_record_view, name="edit_record"),
    path("attendance/", views.manage_attendance_view, name="manage_attendance"),
    path("schedules/create/", views.create_schedule_view, name="create_schedule"),
    path("schedules/<int:pk>/delete/", views.delete_schedule_view, name="delete_schedule"),
    path("notifications/read/", views.mark_notifications_read_view, name="mark_notifications_read"),
]
