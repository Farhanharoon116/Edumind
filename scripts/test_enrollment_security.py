"""Comprehensive 16-case security & workflow test suite for EduMind AI Class Enrollment."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django
django.setup()

from django.core.cache import cache
from django.test import Client
from django.test.utils import setup_test_environment

from apps.accounts.models import User
from apps.academics.models import Subject, Enrollment, EnrollmentRequest, Notification
from apps.students.models import StudentProfile
from apps.teachers.models import TeacherProfile


def main():
    setup_test_environment()
    cache.clear()

    # Create isolated test users & classes (cleaned up at the end)
    t1_user, _ = User.objects.get_or_create(username="test_teacher_1", defaults={"email": "t1@test.local", "role": User.ROLE_TEACHER})
    t1_user.set_password("TestPass123!"); t1_user.save()
    t1, _ = TeacherProfile.objects.get_or_create(user=t1_user, defaults={"employee_id": "T-SEC-1"})

    t2_user, _ = User.objects.get_or_create(username="test_teacher_2", defaults={"email": "t2@test.local", "role": User.ROLE_TEACHER})
    t2_user.set_password("TestPass123!"); t2_user.save()
    t2, _ = TeacherProfile.objects.get_or_create(user=t2_user, defaults={"employee_id": "T-SEC-2"})

    s1_user, _ = User.objects.get_or_create(username="test_student_1", defaults={"email": "s1@test.local", "role": User.ROLE_STUDENT})
    s1_user.set_password("TestPass123!"); s1_user.save()
    s1, _ = StudentProfile.objects.get_or_create(user=s1_user, defaults={"roll_number": "R-SEC-1"})

    s2_user, _ = User.objects.get_or_create(username="test_student_2", defaults={"email": "s2@test.local", "role": User.ROLE_STUDENT})
    s2_user.set_password("TestPass123!"); s2_user.save()
    s2, _ = StudentProfile.objects.get_or_create(user=s2_user, defaults={"roll_number": "R-SEC-2"})

    # 16. Multiple classes belonging to one teacher
    c1 = Subject.objects.create(code="TST-101", title="Test Course A", teacher=t1)
    c2 = Subject.objects.create(code="TST-102", title="Test Course B", teacher=t1)
    c_other = Subject.objects.create(code="TST-201", title="Other Teacher Class", teacher=t2)
    assert Subject.objects.filter(teacher=t1).count() == 2
    assert c1.join_code != c2.join_code != c_other.join_code
    print("16. Multiple classes per teacher with unique join codes OK")

    c_student = Client()
    c_teacher = Client()
    assert c_student.login(username="test_student_1", password="TestPass123!")
    assert c_teacher.login(username="test_teacher_1", password="TestPass123!")

    try:
        # 2. Invalid joining code
        r = c_student.post("/students/join-class/", {"action": "lookup", "join_code": "BADCODE9"})
        assert b"Invalid joining code" in r.content
        print(" 2. Invalid joining code rejected OK")

        # 1. Valid joining code (lookup previews, confirm creates PENDING — NOT auto-enrolled)
        r = c_student.post("/students/join-class/", {"action": "lookup", "join_code": c1.join_code})
        assert b"TST-101" in r.content and not Enrollment.objects.filter(student=s1, subject=c1).exists()
        r = c_student.post("/students/join-class/", {"action": "confirm", "join_code": c1.join_code})
        assert r.status_code == 302
        req1 = EnrollmentRequest.objects.get(student=s1, subject=c1)
        assert req1.status == "pending" and not Enrollment.objects.filter(student=s1, subject=c1).exists()
        print(" 1. Valid joining code creates pending request (no auto-enroll) OK")

        # 10. Duplicate pending request prevention
        r = c_student.post("/students/join-class/", {"action": "confirm", "join_code": c1.join_code})
        assert b"already have a pending request" in r.content
        assert EnrollmentRequest.objects.filter(student=s1, subject=c1, status="pending").count() == 1
        print("10. Duplicate pending request prevented OK")

        # 5. Teacher approval
        r = c_teacher.post(f"/academics/requests/{req1.id}/approve/")
        assert r.status_code == 302
        req1.refresh_from_db()
        assert req1.status == "approved" and Enrollment.objects.filter(student=s1, subject=c1).exists()
        print(" 5. Teacher approval creates enrollment OK")

        # 9. Duplicate enrollment prevention
        r = c_student.post("/students/join-class/", {"action": "confirm", "join_code": c1.join_code})
        assert b"already enrolled" in r.content
        assert Enrollment.objects.filter(student=s1, subject=c1).count() == 1
        print(" 9. Duplicate enrollment prevented OK")

        # 3. Deactivated joining code
        c_teacher.post(f"/academics/subjects/{c2.id}/toggle-code/")
        c2.refresh_from_db()
        assert c2.join_code_active is False
        r = c_student.post("/students/join-class/", {"action": "lookup", "join_code": c2.join_code})
        assert b"deactivated" in r.content
        print(" 3. Deactivated joining code blocked OK")

        # 4. Regenerated joining code
        old_code = c2.join_code
        c_teacher.post(f"/academics/subjects/{c2.id}/regenerate-code/")
        c2.refresh_from_db()
        assert c2.join_code != old_code and c2.join_code_active is True
        r_old = c_student.post("/students/join-class/", {"action": "lookup", "join_code": old_code})
        assert b"Invalid joining code" in r_old.content
        print(" 4. Regenerated joining code invalidates old code OK")

        # 6. Teacher rejection
        c_student.post("/students/join-class/", {"action": "confirm", "join_code": c2.join_code})
        req2 = EnrollmentRequest.objects.get(student=s1, subject=c2, status="pending")
        c_teacher.post(f"/academics/requests/{req2.id}/reject/")
        req2.refresh_from_db()
        assert req2.status == "rejected" and not Enrollment.objects.filter(student=s1, subject=c2).exists()
        print(" 6. Teacher rejection blocks enrollment OK")

        # 15 & 7. Username-based invitation + student approval
        c_teacher.post(f"/academics/subjects/{c2.id}/invite/", {"username": "test_student_2"})
        inv = EnrollmentRequest.objects.get(student=s2, subject=c2, origin="teacher_invite", status="pending")
        assert not Enrollment.objects.filter(student=s2, subject=c2).exists()
        c_s2 = Client()
        assert c_s2.login(username="test_student_2", password="TestPass123!")
        c_s2.post(f"/students/enrollment-requests/{inv.id}/approve/")
        inv.refresh_from_db()
        assert inv.status == "approved" and Enrollment.objects.filter(student=s2, subject=c2).exists()
        print("15 & 7. Username invitation + student approval OK")

        # 8. Student rejection of invitation
        c_teacher.post(f"/academics/subjects/{c1.id}/invite/", {"username": "test_student_2"})
        inv2 = EnrollmentRequest.objects.get(student=s2, subject=c1, origin="teacher_invite", status="pending")
        c_s2.post(f"/students/enrollment-requests/{inv2.id}/reject/")
        inv2.refresh_from_db()
        assert inv2.status == "rejected" and not Enrollment.objects.filter(student=s2, subject=c1).exists()
        print(" 8. Student rejection of invitation OK")

        # 11. Unauthorized access to another teacher's class
        r_unauth = c_teacher.post(f"/academics/subjects/{c_other.id}/regenerate-code/")
        assert r_unauth.status_code == 404
        print("11. Unauthorized access to another teacher's class blocked (404) OK")

        # 12. Teacher cannot browse all students (no directory exposed)
        r_dir = c_teacher.get("/academics/subjects/")
        assert b"ali_student" not in r_dir.content and b"sara_student" not in r_dir.content
        r_tdash = c_teacher.get("/teachers/dashboard/")
        assert b"Ali Raza" not in r_tdash.content and b"Sara Malik" not in r_tdash.content
        print("12. Teacher cannot browse platform-wide student directory OK")

        # 13. Student cannot access another student's information or teacher pages
        assert c_student.get("/teachers/dashboard/").status_code == 403
        assert c_student.get("/academics/subjects/").status_code == 403
        assert c_student.post(f"/students/enrollment-requests/{inv.id}/reject/").status_code == 404
        print("13. Student cross-account & teacher-route access blocked OK")

        # 14. Unauthorized enrollment attempts (student calling teacher invite/approve)
        assert c_student.post(f"/academics/subjects/{c1.id}/invite/", {"username": "test_student_2"}).status_code == 403
        assert c_student.post(f"/academics/requests/{req1.id}/approve/").status_code == 403
        print("14. Unauthorized enrollment endpoints blocked (403) OK")

        print("\nALL 16 ENROLLMENT & SECURITY TESTS PASSED!")
    finally:
        # Clean up isolated test data
        Notification.objects.filter(recipient__username__startswith="test_").delete()
        Subject.objects.filter(code__startswith="TST-").delete()
        User.objects.filter(username__startswith="test_").delete()
        cache.clear()


if __name__ == "__main__":
    main()
