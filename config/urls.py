from django.contrib import admin
from django.urls import path, include
from apps.accounts.views import home_view

urlpatterns = [
    path("", home_view, name="home"),
    path("admin/", admin.site.urls),
    path("accounts/", include("apps.accounts.urls")),
    path("students/", include("apps.students.urls")),
    path("teachers/", include("apps.teachers.urls")),
    path("academics/", include("apps.academics.urls")),
    path("assessments/", include("apps.assessments.urls")),
    path("ai/", include("apps.ai_services.urls")),
]
