from django.urls import path
from apps.accounts import views

app_name = "accounts"

urlpatterns = [
    path("login/", views.login_view, name="login"),
    path("logout/", views.logout_view, name="logout"),
    path("redirect/", views.role_redirect_view, name="role_redirect"),
    path("register/student/", views.register_student_view, name="register_student"),
    path("register/teacher/", views.register_teacher_view, name="register_teacher"),
]
