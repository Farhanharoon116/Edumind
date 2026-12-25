from django.contrib import messages
from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.db import transaction, IntegrityError
from django.shortcuts import render, redirect

from apps.accounts.forms import LoginForm, StudentRegistrationForm, TeacherRegistrationForm
from apps.accounts.models import User
from apps.students.models import StudentProfile
from apps.teachers.models import TeacherProfile


def home_view(request):
    if request.user.is_authenticated:
        return redirect("accounts:role_redirect")
    return render(request, "home.html")


@login_required
def role_redirect_view(request):
    user = request.user
    if user.role == User.ROLE_TEACHER:
        return redirect("teachers:dashboard")
    if user.role == User.ROLE_STUDENT:
        return redirect("students:dashboard")
    return redirect("/admin/")


def login_view(request):
    if request.user.is_authenticated:
        return redirect("accounts:role_redirect")
    form = LoginForm(request, data=request.POST or None)
    if request.method == "POST" and form.is_valid():
        login(request, form.get_user())
        return redirect("accounts:role_redirect")
    return render(request, "accounts/login.html", {"form": form})


def logout_view(request):
    if request.method == "POST":
        logout(request)
        messages.info(request, "You have been logged out safely.")
    return redirect("accounts:login")


def register_student_view(request):
    if request.user.is_authenticated:
        return redirect("accounts:role_redirect")
    form = StudentRegistrationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        try:
            with transaction.atomic():
                user = form.save(commit=False)
                user.role = User.ROLE_STUDENT
                user.email = form.cleaned_data["email"]
                user.first_name = form.cleaned_data["first_name"]
                user.last_name = form.cleaned_data["last_name"]
                user.save()
                StudentProfile.objects.create(
                    user=user,
                    roll_number=form.cleaned_data["roll_number"].strip(),
                    program=form.cleaned_data["program"].strip(),
                    semester=form.cleaned_data["semester"],
                )
            login(request, user)
            messages.success(request, "Welcome to EduMind AI! Your student account is ready.")
            return redirect("students:dashboard")
        except IntegrityError:
            form.add_error("roll_number", "This roll number is already registered.")
    return render(request, "accounts/register_student.html", {"form": form})


def register_teacher_view(request):
    if request.user.is_authenticated:
        return redirect("accounts:role_redirect")
    form = TeacherRegistrationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        try:
            with transaction.atomic():
                user = form.save(commit=False)
                user.role = User.ROLE_TEACHER
                user.email = form.cleaned_data["email"]
                user.first_name = form.cleaned_data["first_name"]
                user.last_name = form.cleaned_data["last_name"]
                user.save()
                TeacherProfile.objects.create(
                    user=user,
                    employee_id=form.cleaned_data["employee_id"].strip(),
                    department=form.cleaned_data["department"].strip(),
                    designation=form.cleaned_data["designation"].strip(),
                )
            login(request, user)
            messages.success(request, "Welcome to EduMind AI! Your teacher account is ready.")
            return redirect("teachers:dashboard")
        except IntegrityError:
            form.add_error("employee_id", "This employee ID is already registered.")
    return render(request, "accounts/register_teacher.html", {"form": form})
