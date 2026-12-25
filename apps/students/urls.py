from django.urls import path
from apps.students import views

app_name = "students"

urlpatterns = [
    path("dashboard/", views.student_dashboard_view, name="dashboard"),
]
