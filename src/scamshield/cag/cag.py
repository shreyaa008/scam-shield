"""Stage 4: Cache-Augmented Generation (CAG).

RAG searches the knowledge base for every question. CAG skips the search: the WHOLE
(small) knowledge base is placed in the prompt, and the LLM provider caches that long
prefix, so repeat calls are faster and cheaper.

CAG works when the knowledge base is small and changes rarely (ours is about 2,000 words).
It breaks when the knowledge base is bigger than the model's context window or changes often.
Compare it with RAG using eval_rag.py ideas: same questions, measure accuracy, time and cost.

Needs an Anthropic API key: CAG is about how an LLM reads a long prompt, so there is no
meaningful no-LLM fallback.
"""
import time

from .. import config
from ..rag.chunking import load_documents
from ..rag.generator import LANGUAGE_NAMES


class CAGAnswerer:
    def __init__(self):
        documents = load_documents()
        self.context = "\n\n".join(f"### {doc['title']}\n{doc['text']}" for doc in documents)
        self.word_count = len(self.context.split())
        self._client = None

    def answer(self, masked_message: str, verdict: str, score: float, language: str = "en") -> dict:
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError("CAG needs ANTHROPIC_API_KEY in your .env file.")
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

        instructions = (
            "You are Scam Shield. Help people, especially elderly people, understand whether a message "
            f"might be a scam. Answer in {LANGUAGE_NAMES.get(language, LANGUAGE_NAMES['en'])}, in short "
            "sentences: what it looks like, 2-3 warning signs, 2-3 steps to take now. Use ONLY the "
            "knowledge base below. If it does not cover the message, say you are not sure and advise "
            "calling the bank on the number printed on the card. Never ask for an OTP or PIN."
        )
        started = time.perf_counter()
        response = self._client.messages.create(
            model=config.LLM_MODEL,
            max_tokens=500,
            system=[
                # The long, unchanging part is marked cacheable (prompt caching). Providers only
                # cache prefixes above a minimum length, so a very short KB is simply not cached.
                {
                    "type": "text",
                    "text": f"{instructions}\n\nKNOWLEDGE BASE:\n{self.context}",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": f'Detector verdict: {verdict} (score {score:.2f}).\n'
                    f'Message to check:\n"""{masked_message}"""',
                }
            ],
        )
        return {
            "text": response.content[0].text.strip(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "usage": response.usage.model_dump() if hasattr(response.usage, "model_dump") else {},
        }
