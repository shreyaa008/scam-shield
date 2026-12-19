"""Stage 3: the retrieval step of RAG: question in, best matching chunks out."""
from .. import config
from ..data import load_seed
from .chunking import load_documents, make_chunks
from .embeddings import get_embedder
from .vector_store import make_store


class Retriever:
    def __init__(
        self,
        embedder,
        store,
        top_k: int = config.TOP_K,
        min_score: float | None = None,
        documents: dict | None = None,
    ):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        # doc_id -> document, so a hit can also carry its full text (used by the no-LLM template)
        self.documents = documents or {}
        # If the user set no cut-off, use the default that suits this embedder.
        if min_score is None:
            min_score = config.MIN_RETRIEVAL_SCORE
        if min_score is None:
            min_score = embedder.default_min_score
        self.min_score = min_score

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        min_score: float | None = None,
        unique_docs: bool = True,
    ) -> list[dict]:
        """Return up to k chunks whose similarity is at least min_score.

        The cut-off lets the system say "I found nothing relevant" instead of passing
        weak matches to the LLM, which is one way to reduce hallucination.

        unique_docs=True keeps only the best chunk of each document, so the answer cites
        three different notes rather than three pieces of the same note.
        """
        k = k or self.top_k
        cutoff = self.min_score if min_score is None else min_score
        query_vector = self.embedder.encode([query])[0]
        # Fetch extra chunks, because removing duplicates from the same document shrinks the list.
        candidates = self.store.search(query_vector, k * 4 if unique_docs else k)
        hits, seen_docs = [], set()
        for score, item in candidates:
            if score < cutoff:
                continue
            if unique_docs and item["doc_id"] in seen_docs:
                continue
            seen_docs.add(item["doc_id"])
            doc = self.documents.get(item["doc_id"], {})
            hits.append({"score": score, **item, "doc_text": doc.get("text", "")})
            if len(hits) == k:
                break
        return hits


def build_retriever(
    chunk_size: int = config.CHUNK_SIZE_WORDS,
    overlap: int = config.CHUNK_OVERLAP_WORDS,
    embedder=None,
    store=None,
) -> Retriever:
    """Load the knowledge base, chunk it, embed the chunks and index them."""
    documents = load_documents()
    chunks = make_chunks(documents, chunk_size, overlap)
    texts = [chunk["text"] for chunk in chunks]

    if embedder is None:
        # The TF-IDF fallback needs a vocabulary: use the chunks plus our example messages.
        corpus = texts + load_seed()["message"].tolist()
        embedder = get_embedder(corpus)

    store = store or make_store()
    store.add(embedder.encode(texts), chunks)
    return Retriever(embedder, store, documents={doc["doc_id"]: doc for doc in documents})
