import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from scamshield import config
from scamshield.api import main as api_main
from scamshield.api.main import app


class FakeDetector:
    def predict(self, image):
        return {"verdict": "likely_fake", "fake_probability": 0.9, "threshold": 0.5, "advice": "check your bank"}


@pytest.fixture()
def client(pipeline, monkeypatch):
    """The app's startup normally loads trained models from models/. Tests must not depend on that,
    so startup is given the temporary test pipeline and no image detector instead."""
    monkeypatch.setattr(api_main, "ScamShieldPipeline", lambda: pipeline)
    monkeypatch.setattr(api_main, "load_image_detector", lambda: None)
    with TestClient(app) as c:
        yield c


def png_bytes(size=(20, 20)):
    buf = io.BytesIO(); Image.new("RGB", size, "white").save(buf, "PNG"); return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["image_detector_loaded"] is False


def test_homepage_is_served(client):
    assert "Scam Shield" in client.get("/").text


def test_check_message_scam_end_to_end(client):
    r = client.post("/check-message", json={"text": "Your SBI account will be blocked today, update KYC at http://x.example and share OTP", "language": "en"})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] in {"scam", "unsure"} and body["explanation"] and "latency_ms" in body


def test_check_message_safe(client):
    # The test model is trained on only the small seed file, so a borderline sentence may be "unsure".
    # What must never happen is a normal family message being called a scam.
    assert client.post("/check-message", json={"text": "Mom I will be home by 7 tonight"}).json()["verdict"] != "scam"


@pytest.mark.parametrize("payload", [
    {"text": ""}, {"text": "   "}, {"text": "ab"}, {"text": "x" * 3000}, {"text": "hello there", "language": "fr"},
    {}, {"text": 123}, {"text": None},
])
def test_check_message_rejects_bad_input_with_422(client, payload):
    assert client.post("/check-message", json=payload).status_code == 422


def test_non_json_body_is_422(client):
    assert client.post("/check-message", content=b"not json", headers={"content-type": "application/json"}).status_code == 422


def test_null_bytes_are_removed(client):
    assert client.post("/check-message", json={"text": "hello\u0000 there friend"}).status_code == 200


@pytest.mark.parametrize("language", ["en", "hi", "pa", "hinglish"])
def test_every_language_is_accepted(client, language):
    assert client.post("/check-message", json={"text": "Update KYC link or account blocked", "language": language}).status_code == 200


def test_stats_counts_cache_hits(client):
    body = {"text": "Update KYC link or your account will be blocked today"}
    client.post("/check-message", json=body); client.post("/check-message", json=body)
    assert client.get("/stats").json()["exact_hits"] == 1


def test_raw_message_is_not_logged(client, caplog):
    secret = "my secret account 123456789012 please help me now"
    with caplog.at_level("INFO"):
        client.post("/check-message", json={"text": secret})
    assert "123456789012" not in caplog.text and "secret account" not in caplog.text


# ------------------------------------------------------------------ images
def test_image_503_without_model(client):
    assert client.post("/check-image", files={"file": ("a.png", png_bytes(), "image/png")}).status_code == 503


def test_image_400_for_non_image(client):
    assert client.post("/check-image", files={"file": ("a.png", b"hello", "image/png")}).status_code == 400


def test_image_413_when_too_large(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_IMAGE_BYTES", 1000)
    assert client.post("/check-image", files={"file": ("a.png", b"0" * 5000, "image/png")}).status_code == 413


def test_image_missing_file_is_422(client):
    assert client.post("/check-image").status_code == 422


def test_image_happy_path_with_fake_detector(client):
    app.state.image_detector = FakeDetector()
    r = client.post("/check-image", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200 and r.json()["verdict"] == "likely_fake"


def test_image_detector_crash_is_500_not_a_traceback(client):
    class Crashing:
        def predict(self, image): raise RuntimeError("model exploded")
    app.state.image_detector = Crashing()
    r = client.post("/check-image", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 500 and "exploded" not in r.text