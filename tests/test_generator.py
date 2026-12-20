import json

import pytest

# These tests need the Anthropic library (installed with requirements-ml.txt). Without it they are
# skipped, not failed: everything else in the project works without it.
anthropic = pytest.importorskip("anthropic")
try:
    import httpx2 as httpx  # newer anthropic versions use the httpx2 package
except ImportError:
    import httpx  # older versions use plain httpx

from scamshield import config
from scamshield.cag.cag import CAGAnswerer
from scamshield.rag.generator import NO_SOURCE_TEXT, Generator, build_user_prompt, shorten

HITS = [{"title": "UPI refund scam", "text": "t", "body": "Never scan a QR code to receive money.", "doc_text": ""}]


def mock_client(seen, status=200):
    def handler(request):
        seen.append(json.loads(request.content))
        if status != 200:
            return httpx.Response(status, json={"type": "error", "error": {"type": "api_error", "message": "boom"}})
        return httpx.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": "x", "stop_reason": "end_turn",
            "stop_sequence": None, "content": [{"type": "text", "text": "  Looks like a scam [1]  "}],
            "usage": {"input_tokens": 1, "output_tokens": 1}})
    return anthropic.Anthropic(api_key="k", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_template_without_hits_is_careful():
    assert Generator("template").explain("x", "scam", 0.9, [], "en") == NO_SOURCE_TEXT


def test_template_for_unsure_does_not_claim_scam():
    out = Generator("template").explain("x", "unsure", 0.4, HITS, "en")
    assert "not sure" in out and "looks like a scam" not in out


def test_auto_backend_without_key_is_template():
    assert Generator("auto").backend == "template"


def test_anthropic_request_shape():
    seen = []
    g = Generator("anthropic"); g._client = mock_client(seen)
    assert g.explain("pay now", "scam", 0.93, HITS, "hinglish") == "Looks like a scam [1]"
    body = seen[0]
    assert body["model"] == config.LLM_MODEL and "Hinglish" in body["system"]
    assert "[1] UPI refund scam: Never scan" in body["messages"][0]["content"]
    assert "temperature" not in body  # newer SDK/model versions reject it


def test_anthropic_error_falls_back_to_template():
    g = Generator("anthropic"); g._client = mock_client([], status=500)
    assert "looks like a scam" in g.explain("pay now", "scam", 0.93, HITS, "en")


def test_cag_request_uses_prompt_caching(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "k")
    seen = []
    c = CAGAnswerer(); c._client = mock_client(seen)
    out = c.answer("pay now", "scam", 0.9, "en")
    assert out["text"] == "Looks like a scam [1]"
    assert seen[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "KNOWLEDGE BASE" in seen[0]["system"][0]["text"]


def test_cag_without_key_raises_clear_error(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        CAGAnswerer().answer("x", "scam", 0.9)


def test_prompt_without_sources_says_so():
    assert "(no sources found)" in build_user_prompt("hi", [])


def test_shorten():
    assert shorten("short", 50) == "short"
    cut = shorten("word " * 100, 50)
    assert len(cut) <= 55 and cut.endswith("...")


def test_explain_ex_reports_the_real_language():
    seen = []
    g = Generator("anthropic"); g._client = mock_client(seen)
    assert g.explain_ex("pay now", "scam", 0.9, HITS, "hi")[1] == "hi"          # AI backend honours the language
    assert Generator("template").explain_ex("x", "scam", 0.9, HITS, "hi")[1] == "en"  # template is always English
    failing = Generator("anthropic"); failing._client = mock_client([], status=500)
    assert failing.explain_ex("x", "scam", 0.9, HITS, "hi")[1] == "en"          # fell back, so English