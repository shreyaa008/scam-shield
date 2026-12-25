"""The whole text flow in one place.

    message
      -> mask personal data, normalize
      -> exact cache lookup ............................ hit: return immediately
      -> classifier (baseline or BERT) -> verdict
      -> "safe": short note, done
      -> "scam" / "unsure":
           semantic cache lookup (same meaning + same verdict) ... hit: reuse explanation
           otherwise: retrieve sources (RAG) or use the whole KB (CAG),
                      generate the explanation, and store it in the cache
"""
import logging
import time

from . import config
from .cache.answer_cache import AnswerCache
from .cag.cag import CAGAnswerer
from .rag.generator import Generator
from .rag.retriever import build_retriever
from .text.classifier import load_classifier
from .text.preprocess import mask_pii, normalize
from .text.rules import red_flags

logger = logging.getLogger(__name__)

SAFE_NOTE = (
    "This message does not show strong scam signs. Still, never share your OTP, PIN or password, "
    "and do not click links you did not expect."
)


LANGUAGE_NAMES = {"hi": "Hindi", "pa": "Punjabi", "hinglish": "Hinglish"}


def language_note(requested: str, used: str, backend: str = "template"):
    """A short honest note when the answer is not in the language the person chose."""
    if requested == used:
        return None
    name = LANGUAGE_NAMES.get(requested, requested)
    if backend == "template":
        return (f"This answer is in English. {name} answers need an AI backend "
                "(set ANTHROPIC_API_KEY, or LLM_BACKEND=free with a free key, in your .env file).")
    return (f"The AI service ({backend}) did not answer, so this is the English fallback. "
            "Look at the terminal for the reason, or run: python scripts/check_llm.py")


class ScamShieldPipeline:
    def __init__(self):
        self.classifier = load_classifier()
        self.retriever = build_retriever()
        self.embedder = self.retriever.embedder
        self.cache = AnswerCache()
        self.generator = Generator()
        self.cag = CAGAnswerer() if config.ANSWER_MODE == "cag" else None
        print(f"pipeline ready: text model={config.TEXT_MODEL}, answer mode={config.ANSWER_MODE}, "
              f"embedder={self.embedder.kind}")

    def check_message(self, text: str, language: str = "en") -> dict:
        started = time.perf_counter()
        masked = mask_pii(text)
        normalized = normalize(text)

        # The cache key includes the backend: answers written by the template must never be served
        # after you switch on an AI backend (or the other way round).
        cache_lang = f"{language}|{self.generator.backend}"
        cached = self.cache.get_exact(normalized, cache_lang)
        if cached is not None:
            return self._finish(cached, "exact", started)

        prediction = self.classifier.predict(text)
        verdict = prediction["verdict"]
        if verdict == "safe" and red_flags(text):
            verdict = "unsure"  # safety net: never call a message asking for an OTP/PIN "safe"
        base = {
            "verdict": verdict,
            "scam_probability": prediction["scam_probability"],
            "threshold": prediction["threshold"],
            "language": language,
        }

        if verdict == "safe":
            result = {**base, "explanation": SAFE_NOTE, "likely_type": None, "sources": [],
                      "language_note": language_note(language, "en", self.generator.backend)}
            self.cache.record_miss()
            self.cache.set(normalized, cache_lang, result)
            return self._finish(result, None, started)

        vector = self.embedder.encode([normalized])[0]
        semantic = self.cache.get_semantic(vector, cache_lang, verdict)
        if semantic is not None:
            reused, _similarity = semantic
            result = {**base, "explanation": reused["explanation"],
                      "likely_type": reused["likely_type"], "sources": reused["sources"],
                      "language_note": reused.get("language_note")}
            return self._finish(result, "semantic", started)

        self.cache.record_miss()
        explanation, hits, used_language = self._explain(masked, verdict, prediction["scam_probability"], language)
        result = {
            **base,
            "explanation": explanation,
            "language_note": language_note(language, used_language, self.generator.backend),
            # Only name a scam type when the detector is clear. For "unsure" we do not guess.
            "likely_type": hits[0]["title"] if (verdict == "scam" and hits) else None,
            "sources": [
                {"n": i, "title": h["title"], "doc_id": h["doc_id"], "source": h["source"],
                 "score": round(h["score"], 3)}
                for i, h in enumerate(hits, start=1)
            ],
        }
        # A fallback answer (AI failed, so the user got English) must NOT be cached, otherwise the
        # next try would be served the same English answer even after the AI service recovers.
        if used_language == language:
            self.cache.set(normalized, cache_lang, result, vector)
        return self._finish(result, None, started)

    # ----------------------------------------------------------------------- #
    def _explain(self, masked: str, verdict: str, score: float, language: str):
        """Build the explanation. Every step has a fallback, so the user always gets an answer."""
        if self.cag is not None:
            try:
                return self.cag.answer(masked, verdict, score, language)["text"], [], language
            except Exception as error:
                logger.warning("CAG failed (%s); falling back to RAG for this request", error)
        try:
            hits = self.retriever.retrieve(masked)
        except Exception as error:
            logger.warning("Retrieval failed (%s); answering without sources", error)
            hits = []
        text, used_language = self.generator.explain_ex(masked, verdict, score, hits, language)
        return text, hits, used_language

    @staticmethod
    def _finish(result: dict, cache_kind, started: float) -> dict:
        return {
            **result,
            "cache": cache_kind,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }