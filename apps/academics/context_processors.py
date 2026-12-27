from apps.academics.models import Notification


def notifications_context(request):
    if request.user.is_authenticated:
        qs = Notification.objects.filter(recipient=request.user, is_read=False)
        return {
            "unread_notifications_count": qs.count(),
            "recent_notifications": list(qs[:5]),
        }
    return {"unread_notifications_count": 0, "recent_notifications": []}
