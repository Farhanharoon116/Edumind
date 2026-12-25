from django.urls import path
from apps.academics import views

app_name = "academics"

urlpatterns = [
    path("subjects/", views.manage_subjects_view, name="manage_subjects"),
    path("records/", views.manage_records_view, name="manage_records"),
    path("records/<int:pk>/edit/", views.edit_record_view, name="edit_record"),
    path("attendance/", views.manage_attendance_view, name="manage_attendance"),
]
