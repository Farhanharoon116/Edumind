"""Seed realistic demo data for EduMind AI examination presentation.

Safe to re-run (uses get_or_create / update_or_create).
Demo credentials:
  Teacher: teacher_demo / EduMind123!
  Student (On Track): ali_student / EduMind123!
  Student (At Risk) : sara_student / EduMind123!
"""

import os
import sys
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django
django.setup()

from apps.accounts.models import User
from apps.students.models import StudentProfile
from apps.teachers.models import TeacherProfile
from apps.academics.models import Subject, Enrollment, Attendance, AcademicRecord
from apps.assessments.models import Assignment, AssignmentSubmission, Quiz, QuizQuestion


def main():
    # Teacher
    t_user, created = User.objects.get_or_create(
        username="teacher_demo",
        defaults={
            "email": "teacher@edumind.local",
            "first_name": "Dr. Ayesha",
            "last_name": "Khan",
            "role": User.ROLE_TEACHER,
        },
    )
    if created:
        t_user.set_password("EduMind123!")
        t_user.save()
    teacher, _ = TeacherProfile.objects.get_or_create(
        user=t_user,
        defaults={
            "employee_id": "EMP-101",
            "department": "AI & Data Science",
            "designation": "Assistant Professor",
        },
    )

    # Subjects
    subj_ml, _ = Subject.objects.get_or_create(
        code="AI-301", defaults={"title": "Machine Learning", "credit_hours": 3, "teacher": teacher}
    )
    subj_dl, _ = Subject.objects.get_or_create(
        code="AI-302", defaults={"title": "Deep Learning", "credit_hours": 3, "teacher": teacher}
    )
    subj_ds, _ = Subject.objects.get_or_create(
        code="DS-201", defaults={"title": "Data Science & EDA", "credit_hours": 3, "teacher": teacher}
    )

    # Student 1: On track
    s1_user, c1 = User.objects.get_or_create(
        username="ali_student",
        defaults={
            "email": "ali@edumind.local",
            "first_name": "Ali",
            "last_name": "Raza",
            "role": User.ROLE_STUDENT,
        },
    )
    if c1:
        s1_user.set_password("EduMind123!")
        s1_user.save()
    ali, _ = StudentProfile.objects.get_or_create(
        user=s1_user,
        defaults={"roll_number": "SMIT-2026-001", "semester": 4, "study_hours_per_week": 9.0, "age": 20},
    )

    # Student 2: At risk
    s2_user, c2 = User.objects.get_or_create(
        username="sara_student",
        defaults={
            "email": "sara@edumind.local",
            "first_name": "Sara",
            "last_name": "Malik",
            "role": User.ROLE_STUDENT,
        },
    )
    if c2:
        s2_user.set_password("EduMind123!")
        s2_user.save()
    sara, _ = StudentProfile.objects.get_or_create(
        user=s2_user,
        defaults={
            "roll_number": "SMIT-2026-002",
            "semester": 4,
            "study_hours_per_week": 2.0,
            "age": 19,
            "past_failures": 1,
        },
    )

    # Enrollments & Academic Records
    records_data = [
        (ali, subj_ml, 15.0, 16.0, 16.0),
        (ali, subj_dl, 13.0, 14.0, 14.0),
        (ali, subj_ds, 16.0, 17.0, 17.0),
        (sara, subj_ml, 7.0, 8.0, 8.0),
        (sara, subj_dl, 9.0, 9.0, 9.0),
        (sara, subj_ds, 10.0, 11.0, 11.0),
    ]
    for st, subj, g1, g2, g3 in records_data:
        Enrollment.objects.get_or_create(student=st, subject=subj, defaults={"semester": st.semester})
        AcademicRecord.objects.update_or_create(
            student=st,
            subject=subj,
            term="Fall 2026",
            defaults={"g1_score": g1, "g2_score": g2, "g3_score": g3},
        )

    # Attendance (last 6 days)
    today = date.today()
    for i in range(6):
        day = today - timedelta(days=i)
        Attendance.objects.update_or_create(
            student=ali, subject=subj_ml, date=day,
            defaults={"status": Attendance.STATUS_PRESENT if i < 5 else Attendance.STATUS_LATE},
        )
        Attendance.objects.update_or_create(
            student=sara, subject=subj_ml, date=day,
            defaults={"status": Attendance.STATUS_ABSENT if i < 3 else Attendance.STATUS_PRESENT},
        )

    # Assignment & Submission
    assign, _ = Assignment.objects.get_or_create(
        subject=subj_ml,
        title="Regression & Classification Lab",
        defaults={
            "description": "Train and compare Linear Regression and Random Forest on the UCI dataset.",
            "due_date": today + timedelta(days=7),
            "max_score": 100.0,
        },
    )
    AssignmentSubmission.objects.update_or_create(
        assignment=assign,
        student=ali,
        defaults={
            "submission_text": "Completed notebook with R²=0.8035 on Random Forest Regressor.",
            "score": 90.0,
            "feedback": "Clean leakage-free pipeline!",
        },
    )

    # Quiz & Questions
    quiz, _ = Quiz.objects.get_or_create(
        subject=subj_ml,
        title="ML Fundamentals Quick Check",
        defaults={"created_by": t_user},
    )
    if quiz.questions.count() == 0:
        QuizQuestion.objects.create(
            quiz=quiz,
            prompt="Why should we run train_test_split BEFORE fitting StandardScaler?",
            options=[
                "To make code shorter",
                "To prevent data leakage from the test set",
                "To increase dataset size",
                "To remove categorical columns",
            ],
            correct_index=1,
            explanation="Fitting scalers on test data leaks test distribution info into training.",
        )
        QuizQuestion.objects.create(
            quiz=quiz,
            prompt="Which metric is MOST important when we want to catch struggling students early?",
            options=[
                "Recall for the Low Performance class",
                "Number of columns",
                "Training speed",
                "Model file size",
            ],
            correct_index=0,
            explanation="High recall minimizes missed at-risk students (false negatives).",
        )

    print("Demo data seeded successfully!")
    print("  Teacher : teacher_demo / EduMind123!")
    print("  Student : ali_student  / EduMind123! (On Track)")
    print("  Student : sara_student / EduMind123! (At Risk)")


if __name__ == "__main__":
    main()
