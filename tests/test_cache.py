import shutil
import subprocess
import time

import numpy as np
import pytest

from scamshield.cache.answer_cache import AnswerCache, MemoryBackend

VEC_A = np.array([1.0, 0.0], dtype=np.float32)
VEC_NEAR = np.array([0.999, 0.0447], dtype=np.float32)
VEC_NEAR /= np.linalg.norm(VEC_NEAR)
VEC_FAR = np.array([0.0, 1.0], dtype=np.float32)


def value(verdict="scam", language="en"):
    return {"explanation": "x", "verdict": verdict, "language": language, "likely_type": "t", "sources": []}


def test_exact_hit_and_miss():
    c = AnswerCache(redis_url="", ttl=60)
    assert c.get_exact("hello", "en") is None
    c.set("hello", "en", value())
    assert c.get_exact("hello", "en")["explanation"] == "x"
    assert c.get_exact("hello", "hi") is None  # same text, other language: different key
    assert c.stats["exact_hits"] == 1


def test_entries_expire():
    c = AnswerCache(redis_url="", ttl=1)
    c.set("hello", "en", value())
    time.sleep(1.2)
    assert c.get_exact("hello", "en") is None


def test_semantic_hit_needs_same_verdict_and_language():
    c = AnswerCache(redis_url="", ttl=60, semantic_threshold=0.92)
    c.set("a", "en", value("scam", "en"), VEC_A)
    assert c.get_semantic(VEC_NEAR, "en", "scam") is not None
    assert c.get_semantic(VEC_NEAR, "en", "unsure") is None
    assert c.get_semantic(VEC_NEAR, "hi", "scam") is None
    assert c.get_semantic(VEC_FAR, "en", "scam") is None  # too different


def test_semantic_ignores_vectors_of_a_different_size():
    c = AnswerCache(redis_url="", ttl=60)
    c.set("a", "en", value(), np.ones(5, dtype=np.float32) / np.sqrt(5))
    assert c.get_semantic(VEC_A, "en", "scam") is None


def test_unreachable_redis_falls_back_to_memory():
    c = AnswerCache(redis_url="redis://127.0.0.1:1/0", ttl=60)
    assert isinstance(c.backend, MemoryBackend)
    c.set("hello", "en", value())
    assert c.get_exact("hello", "en") is not None


def test_backend_failing_midway_switches_to_memory():
    class Broken:
        name = "broken"
        def get(self, key): raise ConnectionError("down")
        def set(self, *a, **k): raise ConnectionError("down")
        def vectors(self): raise ConnectionError("down")

    c = AnswerCache(redis_url="", ttl=60)
    c.backend = Broken()
    assert c.get_exact("x", "en") is None            # no crash
    assert isinstance(c.backend, MemoryBackend)      # switched
    c.set("x", "en", value())
    assert c.get_exact("x", "en") is not None


@pytest.fixture()
def redis_url(tmp_path):
    if not shutil.which("redis-server"):
        pytest.skip("redis-server is not installed")
    port = 6391
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--dir", str(tmp_path)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)
    yield f"redis://127.0.0.1:{port}/0", proc
    proc.terminate()
    proc.wait()


def test_real_redis_roundtrip_semantic_and_ttl(redis_url):
    url, _ = redis_url
    c = AnswerCache(redis_url=url, ttl=1)
    assert c.backend.name != "memory"
    c.set("hello", "en", value(), VEC_A)
    assert c.get_exact("hello", "en")["explanation"] == "x"
    assert c.get_semantic(VEC_NEAR, "en", "scam") is not None
    time.sleep(1.3)
    assert c.get_exact("hello", "en") is None


def test_real_redis_stopped_mid_run_does_not_break(redis_url):
    url, proc = redis_url
    c = AnswerCache(redis_url=url, ttl=60)
    c.set("hello", "en", value())
    proc.terminate(); proc.wait()
    assert c.get_exact("hello", "en") is None
    assert isinstance(c.backend, MemoryBackend)
    c.set("hello", "en", value())
    assert c.get_exact("hello", "en") is not None
