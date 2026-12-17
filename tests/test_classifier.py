import pytest

from scamshield.text.classifier import BaselineClassifier, load_classifier, make_verdict


def test_make_verdict_boundaries():
    assert make_verdict(0.60, 0.60, 0.30) == "scam"      # exactly at the threshold counts as scam
    assert make_verdict(0.599, 0.60, 0.30) == "unsure"
    assert make_verdict(0.30, 0.60, 0.30) == "unsure"    # exactly at the lower edge is unsure
    assert make_verdict(0.299, 0.60, 0.30) == "safe"


def test_baseline_returns_expected_keys(classifier):
    r = classifier.predict("Your account is blocked, click http://x.example and share OTP")
    assert set(r) == {"verdict", "scam_probability", "threshold"}
    assert r["verdict"] in {"scam", "unsure", "safe"} and 0 <= r["scam_probability"] <= 1


def test_obvious_scam_scores_higher_than_obvious_safe(classifier):
    scam = classifier.predict("Congratulations you won a lottery of Rs 25 lakh, pay processing fee to claim prize")
    safe = classifier.predict("Mom I will be home by 7, please keep dinner ready")
    assert scam["scam_probability"] > safe["scam_probability"]


def test_predict_handles_odd_input(classifier):
    for text in ("", "   ", "😀" * 50, "हिंदी में संदेश", "a" * 5000):
        assert classifier.predict(text)["verdict"] in {"scam", "unsure", "safe"}


def test_missing_model_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train it first"):
        BaselineClassifier(tmp_path / "missing.joblib")


def test_unknown_text_model_name():
    with pytest.raises(ValueError, match="Unknown TEXT_MODEL"):
        load_classifier("gpt")
