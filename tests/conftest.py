"""Shared test setup. Tests must never need the internet, an API key or a Redis server,
so settings are fixed here BEFORE scamshield is imported."""
import os

os.environ["EMBEDDER"] = "tfidf"
os.environ["REDIS_URL"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["LLM_BACKEND"] = "template"
os.environ["ANSWER_MODE"] = "rag"
os.environ["SMS_DATA_FILE"] = ""
os.environ["VECTOR_STORE"] = "memory"
# Your real .env must never change test results (python-dotenv does not override values already set).
for _name, _value in {
    "FREE_LLM_API_KEY": "", "FREE_LLM_BASE_URL": "", "FREE_LLM_MODEL": "",
    "FREE_LLM_MAX_TOKENS": "2000", "FREE_LLM_TIMEOUT": "45", "FREE_LLM_REASONING_EFFORT": "",
    "TEXT_MODEL": "baseline", "SEED_WEIGHT": "10", "TOP_K": "3",
    "CACHE_TTL_SECONDS": "3600", "SEMANTIC_CACHE_THRESHOLD": "0.92",
}.items():
    os.environ[_name] = _value

import joblib  # noqa: E402
import pytest  # noqa: E402

from scamshield.data import load_seed, split_data  # noqa: E402
from scamshield.metrics import pick_threshold, pick_unsure_low  # noqa: E402
from scamshield.text.baseline import build_pipeline  # noqa: E402
from scamshield.text.preprocess import normalize  # noqa: E402


@pytest.fixture(scope="session")
def seed_df():
    df = load_seed()
    df["y"] = (df["label"] == "scam").astype(int)
    return df


@pytest.fixture(scope="session")
def baseline_path(tmp_path_factory, seed_df):
    """Train the baseline on the seed data into a temporary file (the real models/ folder is untouched)."""
    train, val, _test = split_data(seed_df)
    pipeline = build_pipeline()
    pipeline.fit(train["message"].map(normalize), train["y"])
    probs = pipeline.predict_proba(val["message"].map(normalize))[:, 1]
    threshold = pick_threshold(val["y"], probs)
    unsure_low = pick_unsure_low(val["y"], probs, threshold)
    path = tmp_path_factory.mktemp("model") / "baseline.joblib"
    joblib.dump({"pipeline": pipeline, "threshold": threshold, "unsure_low": unsure_low}, path)
    return path


@pytest.fixture(scope="session")
def classifier(baseline_path):
    from scamshield.text.classifier import BaselineClassifier

    return BaselineClassifier(baseline_path)


@pytest.fixture(scope="session")
def retriever():
    from scamshield.rag.retriever import build_retriever

    return build_retriever()


@pytest.fixture()
def pipeline(classifier, retriever):
    """A pipeline wired from the real parts, but with a fresh in-memory cache per test."""
    from scamshield.cache.answer_cache import AnswerCache
    from scamshield.pipeline import ScamShieldPipeline
    from scamshield.rag.generator import Generator

    p = ScamShieldPipeline.__new__(ScamShieldPipeline)
    p.classifier = classifier
    p.retriever = retriever
    p.embedder = retriever.embedder
    p.cache = AnswerCache(redis_url="")
    p.generator = Generator("template")
    p.cag = None
    return p