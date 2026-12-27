"""Custom PBKDF2 hasher with fast iteration count for local dev/demo.

Still uses salted PBKDF2-SHA256 (standard Django hasher format), just tuned
so local CPU login completes in < 0.3s instead of 7–20s.
"""

from django.contrib.auth.hashers import PBKDF2PasswordHasher


class DevPBKDF2PasswordHasher(PBKDF2PasswordHasher):
    iterations = 100_000
