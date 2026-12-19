"""Stage 3: turn text into embedding vectors (lists of numbers that represent meaning).

Two embedders with the same interface:
  - SentenceTransformerEmbedder: real semantic embeddings (understands "prize" ~ "reward",
    and a multilingual model handles Hindi and Hinglish better). Needs requirements-ml.txt.
  - TfidfEmbedder: a fallback that only matches words. It lets the whole project run with
    no heavy install, and makes a good before/after comparison for Lesson 5.

Both return unit-length vectors, so a plain dot product equals cosine similarity.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .. import config


class SentenceTransformerEmbedder:
    kind = "sentence-transformers"
    default_min_score = 0.30  # cosine scores of related texts are usually 0.3-0.7 here

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer  # heavy import, done lazily

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts) -> np.ndarray:
        vectors = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class TfidfEmbedder:
    kind = "tfidf"
    default_min_score = 0.08  # TF-IDF cosine scores are much lower than real embeddings

    def __init__(self, corpus: list[str]):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(corpus)

    def encode(self, texts) -> np.ndarray:
        matrix = self.vectorizer.transform(list(texts)).toarray().astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # avoid dividing an all-zero vector by zero
        return matrix / norms


def get_embedder(corpus: list[str]):
    """Pick an embedder from config.EMBEDDER. `corpus` is used only by the TF-IDF fallback."""
    choice = config.EMBEDDER
    if choice not in ("auto", "tfidf", "sentence-transformers"):
        raise ValueError(f"Unknown EMBEDDER '{choice}'. Use 'auto', 'sentence-transformers' or 'tfidf'.")
    if choice == "tfidf":
        return TfidfEmbedder(corpus)
    try:
        return SentenceTransformerEmbedder()
    except Exception as error:
        # Not just ImportError: a first run without internet, a blocked network or a wrong model
        # name all fail while loading the model, and the app should not crash because of that.
        if choice == "sentence-transformers":
            raise RuntimeError(
                f"Could not load the embedding model '{config.EMBEDDING_MODEL}' ({type(error).__name__}). "
                "Check your internet connection and the model name, or set EMBEDDER=tfidf."
            ) from error
        reason = "is not installed" if isinstance(error, ImportError) else f"could not be loaded ({type(error).__name__})"
        print(f"sentence-transformers {reason}: using the TF-IDF embedder instead.")
        return TfidfEmbedder(corpus)
