"""Central settings for Scam Shield.

Every tunable number lives here so that experiments are easy to repeat and the
decision log can say exactly which setting produced which result.
Values can be overridden with environment variables or a .env file
(see .env.example).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------- #
# Paths (this file is src/scamshield/config.py, so the project root is 2 up)
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
WEB_DIR = ROOT / "web"

KB_DIR = DATA_DIR / "knowledge_base"
SEED_CSV = DATA_DIR / "seed" / "scam_seed.csv"
# The SMS Spam Collection comes in two common formats. Both hold the same 5,572 messages:
#   Kaggle: data/raw/spam.csv          (columns v1 = label, v2 = message)
#   UCI:    data/raw/SMSSpamCollection (tab-separated, no header)
# Put ONE of them in data/raw/. To use a file stored somewhere else, set SMS_DATA_FILE in .env.
KAGGLE_FILE = DATA_DIR / "raw" / "spam.csv"
UCI_FILE = DATA_DIR / "raw" / "SMSSpamCollection"
SMS_DATA_FILE = os.getenv("SMS_DATA_FILE", "")
RAG_EVAL_CSV = DATA_DIR / "eval" / "rag_questions.csv"
HOLDOUT_CSV = DATA_DIR / "eval" / "indian_holdout.csv"  # Indian-style messages the model is NEVER trained on
LORA_DATA_DIR = DATA_DIR / "lora"
IMAGES_DIR = DATA_DIR / "images"

RANDOM_SEED = 42
# Our own Indian examples are few next to the public SMS data, so each counts this many times in training.
SEED_WEIGHT = float(os.getenv("SEED_WEIGHT", "10"))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_optional_float(name: str):
    value = os.getenv(name, "").strip()
    return float(value) if value else None


# --------------------------------------------------------------------------- #
# Text classifier
# --------------------------------------------------------------------------- #
TEXT_MODEL = os.getenv("TEXT_MODEL", "baseline")  # baseline | bert
BASELINE_PATH = MODELS_DIR / "baseline.joblib"
BERT_DIR = MODELS_DIR / "bert"

# --------------------------------------------------------------------------- #
# RAG
# --------------------------------------------------------------------------- #
EMBEDDER = os.getenv("EMBEDDER", "auto")  # auto | sentence-transformers | tfidf
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
VECTOR_STORE = os.getenv("VECTOR_STORE", "memory")  # memory | chroma
CHUNK_SIZE_WORDS = _env_int("CHUNK_SIZE_WORDS", 120)
CHUNK_OVERLAP_WORDS = _env_int("CHUNK_OVERLAP_WORDS", 20)
TOP_K = _env_int("TOP_K", 3)
# None means "use the default for the embedder in use" (see rag/embeddings.py).
MIN_RETRIEVAL_SCORE = _env_optional_float("MIN_RETRIEVAL_SCORE")

# --------------------------------------------------------------------------- #
# Explanation generator
# --------------------------------------------------------------------------- #
LLM_BACKEND = os.getenv("LLM_BACKEND", "auto")  # auto | anthropic | lora | template
ANSWER_MODE = os.getenv("ANSWER_MODE", "rag")  # rag | cag
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
LORA_BASE_MODEL = os.getenv("LORA_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
LORA_ADAPTER_DIR = Path(os.getenv("LORA_ADAPTER_DIR", MODELS_DIR / "lora_adapter"))

# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
REDIS_URL = os.getenv("REDIS_URL", "")  # empty = in-memory cache
CACHE_TTL_SECONDS = _env_int("CACHE_TTL_SECONDS", 3600)
SEMANTIC_CACHE_THRESHOLD = _env_float("SEMANTIC_CACHE_THRESHOLD", 0.92)

# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
IMAGE_MODEL_DIR = Path(os.getenv("IMAGE_MODEL_DIR", MODELS_DIR / "image_detector"))
MAX_IMAGE_BYTES = _env_int("MAX_IMAGE_BYTES", 5_000_000)