from django.contrib import admin
from apps.ai_services.models import (
    PredictionLog,
    AIResource,
    StudyPlan,
    StudyPlanItem,
    AgentSession,
    AgentMessage,
)

admin.site.register(PredictionLog)
admin.site.register(AIResource)
admin.site.register(StudyPlan)
admin.site.register(StudyPlanItem)
admin.site.register(AgentSession)
admin.site.register(AgentMessage)
