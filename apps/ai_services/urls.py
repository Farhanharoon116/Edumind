from django.urls import path
from apps.ai_services import views

app_name = "ai_services"

urlpatterns = [
    path("eda/", views.eda_dashboard_view, name="eda_dashboard"),
    path("predict/", views.ml_predict_view, name="ml_predict"),
    path("digit-recognition/", views.digit_recognition_view, name="digit_recognition"),
    path("generate/", views.genai_content_view, name="genai_content"),
    path("resources/<int:pk>/delete/", views.delete_ai_resource_view, name="delete_ai_resource"),
    path("agent/", views.agent_chat_view, name="agent_chat"),
    path("study-plans/", views.study_plans_view, name="study_plans"),
    path("study-plans/<int:pk>/edit/", views.edit_study_plan_view, name="edit_study_plan"),
    path("study-plans/<int:pk>/delete/", views.delete_study_plan_view, name="delete_study_plan"),
    path("study-plans/items/<int:pk>/toggle/", views.toggle_plan_item_view, name="toggle_plan_item"),
]
