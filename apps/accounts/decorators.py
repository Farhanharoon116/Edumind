from functools import wraps
from django.contrib.auth.decorators import login_required
from django.http import HttpResponseForbidden


def role_required(*allowed_roles):
    """Enforce authentication AND role-based access control on views."""

    def decorator(view_func):
        @login_required
        @wraps(view_func)
        def _wrapped(request, *args, **kwargs):
            user = request.user
            if user.is_superuser or user.role in allowed_roles:
                return view_func(request, *args, **kwargs)
            return HttpResponseForbidden(
                "403 Forbidden: You do not have permission to access this resource."
            )

        return _wrapped

    return decorator
