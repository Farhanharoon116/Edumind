from django.urls import path
from apps.teachers import views

app_name = "teachers"

urlpatterns = [
    path("dashboard/", views.teacher_dashboard_view, name="dashboard"),
]
