from django.db import models


class PredictionLog(models.Model):
    MODEL_ML_REG = "ml_regression"
    MODEL_ML_CLS = "ml_classification"
    MODEL_DL_CNN = "dl_mnist_cnn"
    MODEL_CHOICES = [
        (MODEL_ML_REG, "ML Regression (G3)"),
        (MODEL_ML_CLS, "ML Classification (3-Class)"),
        (MODEL_DL_CNN, "DL CNN (MNIST Digit)"),
    ]

    student = models.ForeignKey(
        "students.StudentProfile",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="prediction_logs",
    )
    model_type = models.CharField(max_length=32, choices=MODEL_CHOICES)
    model_name = models.CharField(max_length=80)
    input_summary = models.JSONField(default=dict)
    predicted_value = models.FloatField(null=True, blank=True)
    predicted_label = models.CharField(max_length=60)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.model_type}: {self.predicted_label} ({self.predicted_value})"


class AIResource(models.Model):
    TYPE_NOTES = "notes"
    TYPE_MCQS = "mcqs"
    TYPE_EXPLANATION = "explanation"
    TYPE_SUMMARY = "summary"
    TYPE_QA = "qa"
    TYPE_CHOICES = [
        (TYPE_NOTES, "Study Notes"),
        (TYPE_MCQS, "MCQs / Quiz"),
        (TYPE_EXPLANATION, "Concept Explanation"),
        (TYPE_SUMMARY, "Topic Summary"),
        (TYPE_QA, "Educational Query"),
    ]

    student = models.ForeignKey(
        "students.StudentProfile",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="ai_resources",
    )
    subject = models.ForeignKey(
        "academics.Subject", on_delete=models.SET_NULL, null=True, blank=True
    )
    resource_type = models.CharField(max_length=20, choices=TYPE_CHOICES)
    topic = models.CharField(max_length=150)
    content = models.TextField()
    generation_mode = models.CharField(max_length=40, default="local-fallback")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.get_resource_type_display()}: {self.topic}"


class StudyPlan(models.Model):
    STATUS_ACTIVE = "active"
    STATUS_COMPLETED = "completed"
    STATUS_CHOICES = [
        (STATUS_ACTIVE, "Active"),
        (STATUS_COMPLETED, "Completed"),
    ]

    student = models.ForeignKey(
        "students.StudentProfile", on_delete=models.CASCADE, related_name="study_plans"
    )
    subject = models.ForeignKey(
        "academics.Subject", on_delete=models.SET_NULL, null=True, blank=True
    )
    title = models.CharField(max_length=150)
    goal = models.TextField()
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default=STATUS_ACTIVE)
    created_by_agent = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.student.roll_number} — {self.title}"


class StudyPlanItem(models.Model):
    plan = models.ForeignKey(StudyPlan, on_delete=models.CASCADE, related_name="items")
    day_number = models.PositiveSmallIntegerField()
    topic = models.CharField(max_length=150)
    activity = models.TextField()
    duration_minutes = models.PositiveSmallIntegerField(default=45)
    is_completed = models.BooleanField(default=False)

    class Meta:
        ordering = ["day_number"]

    def __str__(self) -> str:
        return f"Day {self.day_number}: {self.topic}"


class AgentSession(models.Model):
    student = models.ForeignKey(
        "students.StudentProfile", on_delete=models.CASCADE, related_name="agent_sessions"
    )
    title = models.CharField(max_length=150, default="Personalized Academic Analysis")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class AgentMessage(models.Model):
    ROLE_USER = "user"
    ROLE_ASSISTANT = "assistant"
    ROLE_TOOL = "tool"
    ROLE_CHOICES = [
        (ROLE_USER, "User"),
        (ROLE_ASSISTANT, "Assistant"),
        (ROLE_TOOL, "Tool"),
    ]

    session = models.ForeignKey(AgentSession, on_delete=models.CASCADE, related_name="messages")
    role = models.CharField(max_length=16, choices=ROLE_CHOICES)
    content = models.TextField()
    tool_name = models.CharField(max_length=80, blank=True)
    tool_payload = models.JSONField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]
