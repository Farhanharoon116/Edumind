from django import forms
from apps.academics.models import AcademicRecord, Attendance, Subject


class SubjectForm(forms.ModelForm):
    class Meta:
        model = Subject
        fields = ("code", "title", "credit_hours")
        widgets = {
            "code": forms.TextInput(attrs={"class": "form-control", "placeholder": "e.g. AI-301"}),
            "title": forms.TextInput(attrs={"class": "form-control", "placeholder": "Machine Learning"}),
            "credit_hours": forms.NumberInput(attrs={"class": "form-control", "min": 1, "max": 6}),
        }


class AcademicRecordForm(forms.ModelForm):
    class Meta:
        model = AcademicRecord
        fields = ("student", "subject", "term", "g1_score", "g2_score", "g3_score")
        widgets = {
            "student": forms.Select(attrs={"class": "form-select"}),
            "subject": forms.Select(attrs={"class": "form-select"}),
            "term": forms.TextInput(attrs={"class": "form-control"}),
            "g1_score": forms.NumberInput(attrs={"class": "form-control", "step": "0.5", "min": 0, "max": 20}),
            "g2_score": forms.NumberInput(attrs={"class": "form-control", "step": "0.5", "min": 0, "max": 20}),
            "g3_score": forms.NumberInput(attrs={"class": "form-control", "step": "0.5", "min": 0, "max": 20}),
        }


class AttendanceForm(forms.ModelForm):
    class Meta:
        model = Attendance
        fields = ("student", "subject", "date", "status")
        widgets = {
            "student": forms.Select(attrs={"class": "form-select"}),
            "subject": forms.Select(attrs={"class": "form-select"}),
            "date": forms.DateInput(attrs={"class": "form-control", "type": "date"}),
            "status": forms.Select(attrs={"class": "form-select"}),
        }
