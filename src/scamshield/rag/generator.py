"""Stage 3 and 6: write a plain-language explanation using the retrieved sources.

Backends (config.LLM_BACKEND):
  - "anthropic": a hosted LLM through the Anthropic API (needs ANTHROPIC_API_KEY, a paid account)
  - "free":      any free/cheap service with an OpenAI-style chat API, such as Google Gemini, Groq or
                 OpenRouter (needs FREE_LLM_API_KEY, FREE_LLM_BASE_URL and FREE_LLM_MODEL)
  - "lora":      your own LoRA-tuned small model (Stage 6)
  - "template":  no LLM at all; shows the best source text. Always works, good for testing.
  - "auto":      anthropic if its key exists, else free if its key exists, otherwise template.

The LLM only ever sees the PII-masked message (phone and account numbers hidden).
"""
import logging
import time

from .. import config
from .chunking import parse_sections

logger = logging.getLogger(__name__)

LANGUAGE_NAMES = {
    "en": "simple English",
    "hi": "simple Hindi (Devanagari script)",
    "pa": "simple Punjabi (Gurmukhi script)",
    "hinglish": "simple Hinglish (Hindi written in the English alphabet)",
}

SYSTEM_PROMPT = """You are Scam Shield, a careful assistant that helps people, especially elderly people, \
understand whether a message might be a scam.

Rules:
1. Use ONLY the numbered sources provided. Do not add facts, phone numbers or website names that are not in the sources.
2. Write in {language}. Use short sentences and everyday words.
3. Structure: one line on what this looks like, then 2-3 warning signs from the message, then 2-3 clear steps to take now.
4. After a sentence that uses a source, cite it like [1].
5. If the sources do not clearly cover this message, say you are not sure, and tell the person to call their bank on the number printed on their card or passbook, or to ask a trusted family member.
6. Never ask the person to share an OTP, PIN, password or card details.
7. Never claim to be certain. The detector's verdict was: {verdict} (score {score:.2f})."""

NO_SOURCE_TEXT = (
    "I am not sure about this message. Do not click any link, do not share your OTP, PIN or "
    "password, and do not pay anyone. Contact your bank using the number printed on your card or "
    "passbook, or ask a family member you trust."
)


def build_user_prompt(masked_message: str, hits: list[dict]) -> str:
    sources = "\n".join(
        f"[{i}] {hit['title']}: {hit.get('body', hit['text'])}" for i, hit in enumerate(hits, start=1)
    )
    return f'Message to check:\n"""{masked_message}"""\n\nSources:\n{sources or "(no sources found)"}'


class Generator:
    def __init__(self, backend: str | None = None):
        backend = backend or config.LLM_BACKEND
        if backend == "auto":
            if config.ANTHROPIC_API_KEY:
                backend = "anthropic"
            elif config.FREE_LLM_API_KEY:
                backend = "free"
            else:
                backend = "template"
        self.backend = backend
        self._client = None
        self._http = None  # HTTP client for the "free" backend (tests can replace it)
        self._lora = None
        print(f"explanation backend: {self.backend}")

    def explain(self, masked_message: str, verdict: str, score: float, hits: list[dict], language: str = "en") -> str:
        return self.explain_ex(masked_message, verdict, score, hits, language)[0]

    def explain_ex(self, masked_message: str, verdict: str, score: float, hits: list[dict], language: str = "en"):
        """Like explain(), but also returns the language the text is really written in.
        Only the AI backends can write Hindi, Punjabi or Hinglish; the template is always English."""
        if self.backend == "anthropic":
            try:
                return self._anthropic(masked_message, verdict, score, hits, language), language
            except Exception as error:  # fall back so the user still gets an answer
                logger.warning("LLM call failed (%s); using template answer", error)
        elif self.backend == "free":
            try:
                return self._free(masked_message, verdict, score, hits, language), language
            except Exception as error:
                logger.warning("Free LLM call failed (%s); using template answer", error)
        elif self.backend == "lora":
            try:
                return self._lora_generate(masked_message, language), language
            except Exception as error:
                logger.warning("LoRA model failed (%s); using template answer", error)
        return self._template(verdict, hits), "en"

    # ----------------------------------------------------------------------- #
    def _anthropic(self, masked_message, verdict, score, hits, language) -> str:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        system = SYSTEM_PROMPT.format(
            language=LANGUAGE_NAMES.get(language, LANGUAGE_NAMES["en"]), verdict=verdict, score=score
        )
        response = self._client.messages.create(
            model=config.LLM_MODEL,
            max_tokens=500,
            system=system,
            messages=[{"role": "user", "content": build_user_prompt(masked_message, hits)}],
        )
        return response.content[0].text.strip()

    def _free(self, masked_message, verdict, score, hits, language) -> str:
        """Call any OpenAI-style chat endpoint: POST {base_url}/chat/completions."""
        if not (config.FREE_LLM_API_KEY and config.FREE_LLM_BASE_URL and config.FREE_LLM_MODEL):
            raise RuntimeError("Set FREE_LLM_API_KEY, FREE_LLM_BASE_URL and FREE_LLM_MODEL in .env")
        import httpx

        if self._http is None:
            self._http = httpx.Client(timeout=config.FREE_LLM_TIMEOUT)
        system = SYSTEM_PROMPT.format(
            language=LANGUAGE_NAMES.get(language, LANGUAGE_NAMES["en"]), verdict=verdict, score=score
        )
        payload = {
            "model": config.FREE_LLM_MODEL,
            "max_tokens": config.FREE_LLM_MAX_TOKENS,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": build_user_prompt(masked_message, hits)},
            ],
        }
        url = config.FREE_LLM_BASE_URL.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {config.FREE_LLM_API_KEY}"}
        if config.FREE_LLM_REASONING_EFFORT:  # e.g. "none"/"low": stops "thinking" models from using all tokens
            payload["reasoning_effort"] = config.FREE_LLM_REASONING_EFFORT
        choice = self._post_with_retries(url, headers, payload)
        text = ((choice.get("message") or {}).get("content") or "").strip()
        if not text and choice.get("finish_reason") == "length":
            # The model used all its tokens on hidden thinking. Try once more with a bigger budget.
            payload["max_tokens"] = min(8000, payload["max_tokens"] * 2)
            choice = self._post_with_retries(url, headers, payload)
            text = ((choice.get("message") or {}).get("content") or "").strip()
        if not text:
            raise RuntimeError(f"the model returned no text (finish_reason={choice.get('finish_reason')})")
        return text

    def _post_with_retries(self, url, headers, payload) -> dict:
        """POST once, retrying busy (429/5xx) or slow answers; returns the first choice."""
        import httpx

        response = None
        for attempt in range(3):  # free tiers are often briefly overloaded (503), rate limited (429) or slow
            last = attempt == 2
            try:
                response = self._http.post(url, headers=headers, json=payload)
            except httpx.TimeoutException:
                if last:
                    raise
                continue
            if response.status_code in (429, 500, 502, 503, 504) and not last:
                time.sleep(1.5 * (attempt + 1))
                continue
            break
        response.raise_for_status()
        return response.json()["choices"][0]

    def _lora_generate(self, masked_message, language) -> str:
        if self._lora is None:
            from ..lora.generate import LoraExplainer

            self._lora = LoraExplainer()
        return self._lora.generate(masked_message, language)

    @staticmethod
    def _template(verdict: str, hits: list[dict]) -> str:
        """No-LLM answer. For a clear scam it shows the best matching note; when the detector
        is only unsure it does not pretend to know the scam type, it gives careful advice."""
        if not hits:
            return NO_SOURCE_TEXT
        top = hits[0]
        if verdict != "scam":
            return f'{NO_SOURCE_TEXT}\n\nThe closest scam note I have is "{top["title"]}" [1], which may or may not apply.'
        sections = parse_sections(top.get("doc_text", ""))
        summary = " ".join(sections.get("What it is", []))
        steps = next((lines for name, lines in sections.items() if name.startswith("What to do")), [])
        if not summary and not steps:  # no full document available: fall back to the matched chunk
            summary = top.get("body", top["text"])
        text = f"This message looks like a scam. It is similar to a known scam: {top['title']} [1]."
        if summary:
            text += f"\n\n{shorten(summary, 350)}"
        if steps:
            text += "\n\nWhat to do:\n" + "\n".join(f"- {step}" for step in steps[:4])
        else:
            text += (
                "\n\nDo not click links, do not share your OTP or PIN, and do not pay anyone. "
                "Check with your bank using the number printed on your card or passbook."
            )
        return text


def shorten(text: str, limit: int) -> str:
    """Cut text to about `limit` characters at a word boundary and add '...' if it was cut."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:") + " ..."