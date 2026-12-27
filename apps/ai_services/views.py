"""Thin Django views integrating EDA, ML, DL, Generative AI, and Agentic AI."""

import base64
import json
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import render, redirect, get_object_or_404

from apps.accounts.decorators import role_required
from apps.academics.models import Subject
from apps.ai_services.models import PredictionLog, AIResource, StudyPlan, StudyPlanItem
from apps.ai_services.ml.predictor import (
    predict_student_score,
    classify_student_performance,
    get_model_metrics,
)
from apps.ai_services.dl.predictor import predict_handwritten_digit, get_dl_metrics
from apps.ai_services.generative_ai.client import (
    generate_study_notes,
    generate_mcqs,
    explain_concept,
    summarize_content,
    answer_educational_query,
)
from apps.ai_services.agent.runner import run_academic_agent
from apps.ai_services.agent.tools import tool_get_student_metrics, tool_get_weak_subjects, build_ml_features_from_student


@login_required
def eda_dashboard_view(request):
    summary_path = Path(settings.BASE_DIR) / "reports" / "eda" / "eda_summary.json"
    eda_summary = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            eda_summary = json.load(f)
    return render(request, "ai_services/eda_dashboard.html", {"eda": eda_summary})


@login_required
def ml_predict_view(request):
    metrics = get_model_metrics()
    student = getattr(request.user, "student_profile", None)

    defaults = {
        "G1": 11.0,
        "G2": 11.0,
        "studytime": 2,
        "failures": 0,
        "absences": 4,
        "age": 18,
    }
    if student:
        st_metrics = tool_get_student_metrics(student)
        defaults["G1"] = st_metrics["avg_g1"]
        defaults["G2"] = st_metrics["avg_g2"]
        defaults["absences"] = st_metrics["absences"]
        defaults["age"] = student.age
        defaults["failures"] = student.past_failures
        hrs = student.study_hours_per_week
        defaults["studytime"] = 1 if hrs < 2 else 2 if hrs < 5 else 3 if hrs < 10 else 4

    reg_result = None
    cls_result = None
    error = None

    if request.method == "POST":
        try:
            g1 = float(request.POST.get("G1", defaults["G1"]))
            g2 = float(request.POST.get("G2", defaults["G2"]))
            absences = int(float(request.POST.get("absences", defaults["absences"])))
            studytime = int(request.POST.get("studytime", defaults["studytime"]))
            failures = int(request.POST.get("failures", defaults["failures"]))
            age = int(request.POST.get("age", defaults["age"]))
            defaults.update({"G1": g1, "G2": g2, "absences": absences, "studytime": studytime, "failures": failures, "age": age})

            if student:
                features = build_ml_features_from_student(student, g1=g1, g2=g2, absences=absences)
            else:
                features = build_ml_features_from_student(
                    type("Dummy", (), {"study_hours_per_week": 6, "age": age, "past_failures": failures})(),
                    g1=g1,
                    g2=g2,
                    absences=absences,
                )
            features["studytime"] = studytime
            features["failures"] = failures
            features["age"] = age

            reg_result = predict_student_score(features)
            cls_result = classify_student_performance(features)

            if not reg_result.get("ok"):
                error = reg_result.get("error")
            elif not cls_result.get("ok"):
                error = cls_result.get("error")
            else:
                PredictionLog.objects.create(
                    student=student,
                    model_type=PredictionLog.MODEL_ML_REG,
                    model_name=reg_result["model_name"],
                    input_summary={"G1": g1, "G2": g2, "absences": absences, "studytime": studytime, "failures": failures},
                    predicted_value=reg_result["predicted_score"],
                    predicted_label=reg_result["predicted_band"],
                )
                PredictionLog.objects.create(
                    student=student,
                    model_type=PredictionLog.MODEL_ML_CLS,
                    model_name=cls_result["model_name"],
                    input_summary={"G1": g1, "G2": g2, "absences": absences, "studytime": studytime, "failures": failures},
                    predicted_value=cls_result["low_performance_probability"],
                    predicted_label=cls_result["predicted_class"],
                )
        except ValueError:
            error = "Please enter valid numeric values for all fields."

    return render(
        request,
        "ai_services/ml_predict.html",
        {
            "defaults": defaults,
            "reg_result": reg_result,
            "cls_result": cls_result,
            "error": error,
            "metrics": metrics,
        },
    )


@login_required
def digit_recognition_view(request):
    """Upload a handwritten digit image (0-9) and display CNN prediction + confidence."""
    context = {
        "result": None,
        "error": None,
        "preview_data_url": None,
        "dl_metrics": get_dl_metrics(),
    }

    if request.method == "POST":
        uploaded = request.FILES.get("digit_image")
        if not uploaded:
            context["error"] = "Please choose an image file containing a handwritten digit (0–9)."
        else:
            raw_bytes = uploaded.read()
            result = predict_handwritten_digit(raw_bytes)
            if result.get("ok"):
                content_type = uploaded.content_type or "image/png"
                b64 = base64.b64encode(raw_bytes).decode("ascii")
                context["preview_data_url"] = f"data:{content_type};base64,{b64}"
                context["result"] = result
                PredictionLog.objects.create(
                    student=getattr(request.user, "student_profile", None),
                    model_type=PredictionLog.MODEL_DL_CNN,
                    model_name=result["model_name"],
                    input_summary={"filename": uploaded.name, "auto_inverted": result["auto_inverted"]},
                    predicted_value=result["confidence"],
                    predicted_label=str(result["predicted_digit"]),
                )
            else:
                context["error"] = result.get("error", "Unable to process the uploaded image.")

    return render(request, "ai_services/digit_recognition.html", context)


@login_required
def genai_content_view(request):
    subjects = Subject.objects.all()
    student = getattr(request.user, "student_profile", None)
    resources_qs = (
        AIResource.objects.filter(student=student)
        if student
        else AIResource.objects.all()
    )
    recent_resources = resources_qs[:20]

    active_tab = "notes"
    generated = None
    mcqs = None
    error = None

    # Allow clicking any previously saved resource to view it in full
    view_id = request.GET.get("resource", "").strip()
    if request.method == "GET" and view_id.isdigit():
        generated = resources_qs.filter(pk=int(view_id)).first()
        if generated:
            active_tab = generated.resource_type
            if generated.resource_type == AIResource.TYPE_MCQS:
                try:
                    data = json.loads(generated.content)
                    mcqs = data.get("questions", [])
                except (ValueError, TypeError):
                    mcqs = None

    if request.method == "POST":
        feature = request.POST.get("feature", "notes").strip()
        active_tab = feature
        subject_id = request.POST.get("subject_id") or None
        subject = Subject.objects.filter(pk=subject_id).first() if subject_id else None
        subject_name = subject.title if subject else ""
        academic_level = request.POST.get("academic_level", "undergraduate").strip()
        learning_pref = request.POST.get("learning_preference", "").strip()

        # Pass only minimal non-sensitive educational context
        student_context = {}
        if student:
            student_context["semester"] = student.semester
            weak = tool_get_weak_subjects(student)
            if weak:
                student_context["weak_subject"] = weak[0]["title"]
        if learning_pref:
            student_context["learning_preference"] = learning_pref

        if feature == "notes":
            topic = request.POST.get("topic", "").strip()
            detail_level = request.POST.get("detail_level", "standard").strip()
            res = generate_study_notes(
                subject=subject_name,
                topic=topic,
                academic_level=academic_level,
                detail_level=detail_level,
                student_context=student_context,
            )
            save_type = AIResource.TYPE_NOTES
        elif feature == "mcqs":
            topic = request.POST.get("topic", "").strip()
            difficulty = request.POST.get("difficulty", "intermediate").strip()
            num_questions = request.POST.get("num_questions", 5)
            res = generate_mcqs(
                subject=subject_name,
                topic=topic,
                difficulty=difficulty,
                num_questions=num_questions,
                student_context=student_context,
            )
            save_type = AIResource.TYPE_MCQS
        elif feature == "explanation":
            concept = request.POST.get("concept", "").strip()
            res = explain_concept(
                concept=concept,
                subject=subject_name,
                academic_level=academic_level,
                student_context=student_context,
            )
            save_type = AIResource.TYPE_EXPLANATION
        elif feature == "summary":
            source_text = request.POST.get("source_text", "").strip()
            res = summarize_content(
                text=source_text,
                subject=subject_name,
                academic_level=academic_level,
            )
            save_type = AIResource.TYPE_SUMMARY
        elif feature == "qa":
            question = request.POST.get("question", "").strip()
            res = answer_educational_query(
                question=question,
                subject=subject_name,
                academic_level=academic_level,
                student_context=student_context,
            )
            save_type = AIResource.TYPE_QA
        else:
            res = {"ok": False, "error": f"Unknown AI feature: '{feature}'."}
            save_type = AIResource.TYPE_NOTES

        if res.get("ok"):
            generated = AIResource.objects.create(
                student=student,
                subject=subject,
                resource_type=save_type,
                topic=str(res.get("topic", feature))[:150],
                content=res["content"],
                generation_mode=res["mode"],
            )
            if feature == "mcqs":
                mcqs = res.get("questions", [])
            recent_resources = (
                AIResource.objects.filter(student=student)[:10]
                if student
                else AIResource.objects.all()[:10]
            )
        else:
            error = res.get("error", "Unable to generate content.")

    return render(
        request,
        "ai_services/genai_content.html",
        {
            "subjects": subjects,
            "active_tab": active_tab,
            "generated": generated,
            "mcqs": mcqs,
            "recent_resources": recent_resources,
            "error": error,
        },
    )


@login_required
def delete_ai_resource_view(request, pk):
    student = getattr(request.user, "student_profile", None)
    qs = AIResource.objects.filter(student=student) if student else AIResource.objects.all()
    resource = get_object_or_404(qs, pk=pk)
    if request.method == "POST":
        topic = resource.topic
        resource.delete()
        messages.info(request, f"Deleted saved resource: {topic}.")
    return redirect("ai_services:genai_content")


@role_required("student")
def agent_chat_view(request):
    student = request.user.student_profile
    enrolled_subjects = Subject.objects.filter(enrollments__student=student).distinct()
    selected_code = (request.POST.get("focus_subject_code") or request.GET.get("subject") or "").strip().upper()
    agent_output = None

    if request.method == "POST":
        prompt = request.POST.get("prompt", "").strip()
        # Only accept course codes the student is actually enrolled in
        if selected_code and not enrolled_subjects.filter(code__iexact=selected_code).exists():
            selected_code = ""
        agent_output = run_academic_agent(
            student, prompt, focus_subject_code=selected_code or None
        )
        if agent_output.get("plan"):
            messages.success(request, f"Agent saved roadmap: {agent_output['plan']['title']}")

    plans = StudyPlan.objects.filter(student=student).select_related("subject").prefetch_related("items")[:5]
    return render(
        request,
        "ai_services/agent_chat.html",
        {
            "agent_output": agent_output,
            "plans": plans,
            "enrolled_subjects": enrolled_subjects,
            "selected_code": selected_code,
        },
    )


@role_required("student")
def study_plans_view(request):
    student = request.user.student_profile
    enrolled_subjects = Subject.objects.filter(enrollments__student=student).distinct()
    selected_subject_id = request.GET.get("subject", "").strip()

    plans = StudyPlan.objects.filter(student=student).select_related("subject").prefetch_related("items")
    selected_subject = None
    if selected_subject_id.isdigit():
        selected_subject = enrolled_subjects.filter(pk=int(selected_subject_id)).first()
        if selected_subject:
            plans = plans.filter(subject=selected_subject)

    return render(
        request,
        "ai_services/study_plans.html",
        {
            "plans": plans,
            "enrolled_subjects": enrolled_subjects,
            "selected_subject": selected_subject,
        },
    )


@role_required("student")
def edit_study_plan_view(request, pk):
    plan = get_object_or_404(StudyPlan, pk=pk, student=request.user.student_profile)
    if request.method == "POST":
        title = request.POST.get("title", "").strip()
        goal = request.POST.get("goal", "").strip()
        status = request.POST.get("status", plan.status).strip()
        if title:
            plan.title = title[:150]
        if goal:
            plan.goal = goal
        if status in {StudyPlan.STATUS_ACTIVE, StudyPlan.STATUS_COMPLETED}:
            plan.status = status
        plan.save()

        # Also update optional item topics/durations edited in modal
        for item in plan.items.all():
            new_topic = request.POST.get(f"item_topic_{item.id}", "").strip()
            new_mins = request.POST.get(f"item_mins_{item.id}", "").strip()
            if new_topic:
                item.topic = new_topic[:150]
            if new_mins.isdigit():
                item.duration_minutes = max(10, min(int(new_mins), 240))
            item.save(update_fields=["topic", "duration_minutes"])

        messages.success(request, f"Updated study plan: {plan.title}.")
    return redirect("ai_services:study_plans")


@role_required("student")
def delete_study_plan_view(request, pk):
    plan = get_object_or_404(StudyPlan, pk=pk, student=request.user.student_profile)
    if request.method == "POST":
        title = plan.title
        plan.delete()
        messages.info(request, f"Deleted study plan: {title}.")
    return redirect("ai_services:study_plans")


@role_required("student")
def toggle_plan_item_view(request, pk):
    if request.method == "POST":
        item = get_object_or_404(StudyPlanItem, pk=pk, plan__student=request.user.student_profile)
        item.is_completed = not item.is_completed
        item.save(update_fields=["is_completed"])
    return redirect("ai_services:study_plans")
