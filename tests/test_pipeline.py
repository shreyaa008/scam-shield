from scamshield.pipeline import SAFE_NOTE

SCAM = "Dear customer your SBI account will be blocked today. Update KYC immediately at http://sbi-kyc.example/login and share OTP"
SAFE = "Mom I will reach home by 7 tonight, please keep dinner ready"


def test_scam_flow_has_explanation_and_sources(pipeline):
    r = pipeline.check_message(SCAM, "en")
    assert r["verdict"] in {"scam", "unsure"} and r["explanation"]
    assert r["cache"] is None and r["sources"] and r["latency_ms"] >= 0


def test_safe_message_gets_short_note_without_sources(pipeline):
    r = pipeline.check_message(SAFE, "en")
    assert r["verdict"] == "safe" and r["explanation"] == SAFE_NOTE and r["sources"] == []


def test_second_identical_request_is_an_exact_cache_hit(pipeline):
    first = pipeline.check_message(SCAM, "en")
    second = pipeline.check_message(SCAM, "en")
    assert second["cache"] == "exact" and second["explanation"] == first["explanation"]


def test_phone_number_never_reaches_retriever_or_generator(pipeline, monkeypatch):
    seen = []
    original = pipeline.generator.explain_ex
    monkeypatch.setattr(pipeline.generator, "explain_ex", lambda masked, *a, **k: (seen.append(masked), original(masked, *a, **k))[1])
    pipeline.check_message("Pay the refund fee to 9876543210 or a/c 123456789012 and share OTP urgently http://x.example", "en")
    for text in seen:
        assert "9876543210" not in text and "123456789012" not in text


def test_retrieval_failure_still_returns_an_answer(pipeline, monkeypatch):
    def boom(*a, **k): raise RuntimeError("index broken")
    monkeypatch.setattr(pipeline.retriever, "retrieve", boom)
    monkeypatch.setattr(pipeline.classifier, "predict", lambda t: {"verdict": "scam", "scam_probability": 0.9, "threshold": 0.5})
    r = pipeline.check_message("some scam text here", "en")
    assert r["explanation"] and r["sources"] == []


def test_cag_without_api_key_falls_back_to_rag(pipeline, monkeypatch):
    from scamshield.cag.cag import CAGAnswerer
    pipeline.cag = CAGAnswerer()
    monkeypatch.setattr(pipeline.classifier, "predict", lambda t: {"verdict": "scam", "scam_probability": 0.9, "threshold": 0.5})
    r = pipeline.check_message("Update your KYC using this link or account blocked", "en")
    assert r["explanation"] and r["sources"]


def test_unsure_verdict_does_not_name_a_scam_type(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.classifier, "predict", lambda t: {"verdict": "unsure", "scam_probability": 0.4, "threshold": 0.5})
    r = pipeline.check_message("Your OTP is 482913. Do not share it with anyone.", "en")
    assert r["likely_type"] is None and "not sure" in r["explanation"].lower()


def test_failing_llm_falls_back_to_template(pipeline, monkeypatch):
    from scamshield.rag.generator import Generator
    g = Generator("anthropic")
    g._anthropic = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("API down"))
    pipeline.generator = g
    monkeypatch.setattr(pipeline.classifier, "predict", lambda t: {"verdict": "scam", "scam_probability": 0.9, "threshold": 0.5})
    assert pipeline.check_message("Update your KYC using this link", "en")["explanation"]


def test_hindi_request_with_template_backend_is_honest_about_english(pipeline):
    r = pipeline.check_message(SCAM, "hi")
    assert r["language_note"] and "Hindi" in r["language_note"]


def test_english_request_has_no_language_note(pipeline):
    assert pipeline.check_message(SCAM, "en")["language_note"] is None


def test_safe_message_in_hindi_also_gets_the_note(pipeline):
    r = pipeline.check_message(SAFE, "hi")
    assert r["verdict"] == "safe" and r["language_note"]


def test_cache_is_separate_per_backend(pipeline):
    """An English template answer cached earlier must not be served once an AI backend is switched on."""
    pipeline.check_message(SCAM, "hi")                      # cached under the "template" backend
    pipeline.generator.backend = "free"
    pipeline.generator._free = lambda *a, **k: "HINDI TEXT"
    r = pipeline.check_message(SCAM, "hi")
    assert r["cache"] is None and r["explanation"] == "HINDI TEXT" and r["language_note"] is None


def test_failed_ai_backend_note_mentions_the_ai_service(pipeline):
    pipeline.generator.backend = "free"
    pipeline.generator._free = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("HTTP 404"))
    r = pipeline.check_message(SCAM, "hi")
    assert "free" in r["language_note"] and "check_llm" in r["language_note"]


def test_failed_language_answer_is_not_cached(pipeline, monkeypatch):
    """If the AI could not answer in Hindi, the English fallback must not be remembered."""
    real = pipeline.generator.explain_ex
    monkeypatch.setattr(pipeline.generator, "explain_ex", lambda *a, **k: (real(*a, **k)[0], "en"))
    first = pipeline.check_message(SCAM, language="hi")
    second = pipeline.check_message(SCAM, language="hi")
    assert first["cache"] is None and second["cache"] is None