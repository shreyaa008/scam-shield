"""Stage 4: caching answers, with Redis (or an in-memory dictionary when Redis is not set up).

Two kinds of cache hit:
  - exact:    the cleaned message is identical to one answered before (a hash lookup)
  - semantic: a different message with nearly the same meaning AND the same verdict
              (embedding similarity above a threshold)

Why must the verdict match for a semantic hit? Embeddings capture topic better than truth:
"Your KYC is expired" and "Your KYC is updated" sit very close together but need opposite
answers. Checking the verdict first stops the cache from returning a scam explanation for a
safe message.

Semantic search here scans every stored vector, which is fine for thousands of entries.
For millions you would use a vector index (RediSearch / a vector database).
"""
import hashlib
import json
import logging
import time

import numpy as np

from .. import config

logger = logging.getLogger(__name__)


class MemoryBackend:
    """A dictionary with expiry times. Used when no Redis server is configured."""

    name = "memory"

    def __init__(self):
        self._data: dict = {}
        self._vectors: dict = {}

    def get(self, key: str):
        entry = self._data.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at < time.time():
            self._data.pop(key, None)
            self._vectors.pop(key, None)
            return None
        return value

    def set(self, key: str, value: dict, ttl: int, vector=None) -> None:
        self._data[key] = (value, time.time() + ttl)
        if vector is not None:
            self._vectors[key] = np.asarray(vector, dtype=np.float32)

    def vectors(self):
        for key, vector in list(self._vectors.items()):
            if self.get(key) is not None:  # also drops expired entries
                yield key, vector


class RedisBackend:
    name = "redis"

    def __init__(self, url: str):
        import redis  # lazy import

        # Timeouts matter: without them a server that does not answer can freeze every request.
        self.client = redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
        self.client.ping()  # fail early if the server is not reachable

    def get(self, key: str):
        raw = self.client.get(f"ans:{key}")
        return json.loads(raw) if raw else None

    def set(self, key: str, value: dict, ttl: int, vector=None) -> None:
        self.client.setex(f"ans:{key}", ttl, json.dumps(value))
        if vector is not None:
            self.client.setex(f"vec:{key}", ttl, np.asarray(vector, dtype=np.float32).tobytes())

    def vectors(self):
        for redis_key in self.client.scan_iter("vec:*"):
            raw = self.client.get(redis_key)
            if raw is not None:
                yield redis_key.decode()[len("vec:"):], np.frombuffer(raw, dtype=np.float32)


class AnswerCache:
    def __init__(
        self,
        redis_url: str = config.REDIS_URL,
        ttl: int = config.CACHE_TTL_SECONDS,
        semantic_threshold: float = config.SEMANTIC_CACHE_THRESHOLD,
    ):
        self.ttl = ttl
        self.semantic_threshold = semantic_threshold
        self.backend = self._make_backend(redis_url)
        self.stats = {"exact_hits": 0, "semantic_hits": 0, "misses": 0}
        print(f"cache backend: {self.backend.name}")

    @staticmethod
    def _make_backend(redis_url: str):
        if redis_url:
            try:
                return RedisBackend(redis_url)
            except Exception as error:
                print(f"Redis not available ({error}); using in-memory cache instead.")
        return MemoryBackend()

    @staticmethod
    def make_key(normalized_text: str, language: str) -> str:
        return hashlib.sha256(f"{language}|{normalized_text}".encode("utf-8")).hexdigest()

    def _guard(self, operation, default=None):
        """Run a cache operation. If Redis fails halfway (server stopped, network lost), switch to
        the in-memory cache and carry on: a broken cache must never break the answer itself."""
        try:
            return operation()
        except Exception as error:
            if isinstance(self.backend, MemoryBackend):
                raise  # the in-memory cache has nothing to fall back to
            logger.warning("cache backend '%s' failed (%s); switching to in-memory cache", self.backend.name, error)
            self.backend = MemoryBackend()
            return default

    def get_exact(self, normalized_text: str, language: str):
        key = self.make_key(normalized_text, language)
        value = self._guard(lambda: self.backend.get(key))
        if value is not None:
            self.stats["exact_hits"] += 1
        return value

    def get_semantic(self, vector, language: str, verdict: str):
        """Return (cached_value, similarity) for the closest stored message, or None."""
        found = self._guard(lambda: self._closest(vector, language, verdict))
        if found is not None:
            self.stats["semantic_hits"] += 1
        return found

    def _closest(self, vector, language: str, verdict: str):
        best_key, best_score = None, -1.0
        for key, stored in self.backend.vectors():
            if stored.shape != vector.shape:
                continue  # an old entry made with a different embedder: ignore it
            score = float(np.dot(vector, stored))  # unit vectors: dot product = cosine
            if score > best_score:
                best_key, best_score = key, score
        if best_key is None or best_score < self.semantic_threshold:
            return None
        value = self.backend.get(best_key)
        if value is None or value.get("language") != language or value.get("verdict") != verdict:
            return None
        return value, best_score

    def set(self, normalized_text: str, language: str, value: dict, vector=None) -> None:
        key = self.make_key(normalized_text, language)
        self._guard(lambda: self.backend.set(key, value, self.ttl, vector))

    def record_miss(self) -> None:
        self.stats["misses"] += 1
