"""Smoke-test EduMind AI's DL digit recognition service and Django view."""

import io
import os
import sys
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

from apps.ai_services.dl.predictor import predict_handwritten_digit, get_dl_metrics


def main():
    metrics = get_dl_metrics()
    assert metrics["ok"] is True, metrics
    print("=== get_dl_metrics() OK ===")
    print(f"  test_accuracy={metrics['test_accuracy']} | test_loss={metrics['test_loss']} | params={metrics['total_params']}")

    sample_path = PROJECT_ROOT / "reports" / "dl" / "sample_digit_7.png"

    # 1. Standard MNIST sample (white digit on black background)
    r_std = predict_handwritten_digit(sample_path)
    assert r_std["ok"] is True and r_std["predicted_digit"] == 7, r_std
    print(f"  Standard MNIST '7' -> predicted={r_std['predicted_digit']} ({r_std['confidence']}%, inverted={r_std['auto_inverted']})")

    # 2. Inverted sample (black digit on white background, like Paint/paper photo)
    inv_img = ImageOps.invert(Image.open(sample_path).convert("L")).resize((140, 140))
    buf = io.BytesIO()
    inv_img.save(buf, format="PNG")
    r_inv = predict_handwritten_digit(buf.getvalue())
    assert r_inv["ok"] is True and r_inv["predicted_digit"] == 7 and r_inv["auto_inverted"] is True, r_inv
    print(f"  Inverted 140x140 '7' -> predicted={r_inv['predicted_digit']} ({r_inv['confidence']}%, inverted={r_inv['auto_inverted']})")

    # 3. Invalid bytes
    r_bad = predict_handwritten_digit(b"not-an-image")
    assert r_bad["ok"] is False, r_bad
    print("  Corrupted bytes handled OK ->", r_bad["error"])

    # 4. Unsupported extension
    r_ext = predict_handwritten_digit(PROJECT_ROOT / "data" / "README.md")
    assert r_ext["ok"] is False, r_ext
    print("  Unsupported extension handled OK ->", r_ext["error"])

    # 5. Django view end-to-end test (GET + POST upload)
    import django
    django.setup()
    from django.test import Client
    from django.test.utils import setup_test_environment
    from django.core.files.uploadedfile import SimpleUploadedFile

    setup_test_environment()
    client = Client()
    get_resp = client.get("/ai/digit-recognition/")
    assert get_resp.status_code == 200, get_resp.status_code
    print(f"  Django GET /ai/digit-recognition/ -> HTTP {get_resp.status_code}")

    with open(sample_path, "rb") as f:
        upload = SimpleUploadedFile("sample_digit_7.png", f.read(), content_type="image/png")
    post_resp = client.post("/ai/digit-recognition/", {"digit_image": upload})
    assert post_resp.status_code == 200, post_resp.status_code
    html = post_resp.content.decode("utf-8")
    assert "Predicted Digit" in html and "Top 3 Predictions" in html
    assert post_resp.context["result"]["predicted_digit"] == 7
    print(
        f"  Django POST upload '7' -> HTTP {post_resp.status_code}, "
        f"predicted={post_resp.context['result']['predicted_digit']} ({post_resp.context['result']['confidence']}%)"
    )

    print("\nALL DL SERVICE & DJANGO VIEW TESTS PASSED!")


if __name__ == "__main__":
    main()
