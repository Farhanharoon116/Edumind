from django import forms
from apps.assessments.models import Assignment, AssignmentSubmission


class AssignmentForm(forms.ModelForm):
    class Meta:
        model = Assignment
        fields = ("subject", "title", "description", "due_date", "max_score")
        widgets = {
            "subject": forms.Select(attrs={"class": "form-select"}),
            "title": forms.TextInput(attrs={"class": "form-control"}),
            "description": forms.Textarea(attrs={"class": "form-control", "rows": 3}),
            "due_date": forms.DateInput(attrs={"class": "form-control", "type": "date"}),
            "max_score": forms.NumberInput(attrs={"class": "form-control", "min": 1, "step": "1"}),
        }


class SubmissionGradeForm(forms.ModelForm):
    class Meta:
        model = AssignmentSubmission
        fields = ("score", "feedback")
        widgets = {
            "score": forms.NumberInput(attrs={"class": "form-control form-control-sm", "min": 0, "step": "0.5"}),
            "feedback": forms.TextInput(attrs={"class": "form-control form-control-sm"}),
        }
