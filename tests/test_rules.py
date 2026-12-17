import pytest

from scamshield.text.rules import red_flags


@pytest.mark.parametrize("text", [
    "Your KYC is expired. Share the OTP received to keep your account active.",
    "Please send your UPI PIN to receive the refund",
    "Aapka OTP bhejo turant",
    "Install AnyDesk so our agent can fix your account",
    "Tell me the CVV on the back of your card",
])
def test_requests_are_flagged(text):
    assert red_flags(text)


@pytest.mark.parametrize("text", [
    "Your OTP is 482913. Do not share it with anyone.",
    "Never share your PIN or password with anyone, including bank staff.",
    "Mom I will be home by 7, keep dinner ready",
    "Your order has shipped, track it in the app",
    "",
])
def test_warnings_and_normal_messages_are_not_flagged(text):
    assert red_flags(text) == []


def test_pipeline_raises_safe_to_unsure_when_otp_requested(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.classifier, "predict", lambda t: {"verdict": "safe", "scam_probability": 0.1, "threshold": 0.5})
    assert pipeline.check_message("Your KYC is expired. Share the OTP received to keep your account active.")["verdict"] == "unsure"


def test_pipeline_leaves_genuine_otp_message_safe(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.classifier, "predict", lambda t: {"verdict": "safe", "scam_probability": 0.1, "threshold": 0.5})
    assert pipeline.check_message("Your OTP is 482913. Do not share it with anyone.")["verdict"] == "safe"
