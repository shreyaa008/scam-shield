"""Stage 3: measure retrieval quality and compare chunk sizes.

    python -m scamshield.eval.eval_rag

For each question in data/eval/rag_questions.csv we know which document should be found.
Metrics (document level):
  hit@1: the correct document is the top result
  hit@3: the correct document is among the top 3
  MRR:   mean of 1/rank of the correct document (1.0 is perfect)

The embedder is built once and reused, so only chunking changes between runs: a fair comparison.
Add more questions to the CSV (aim for 50-100, include Hinglish) to make the numbers trustworthy.
"""
import json

import pandas as pd

from .. import config
from ..data import load_seed
from ..rag.chunking import load_documents, make_chunks
from ..rag.embeddings import get_embedder
from ..rag.retriever import Retriever
from ..rag.vector_store import InMemoryVectorStore

CHUNK_SIZES = [40, 80, 120, 200]


def evaluate(embedder, chunk_size: int, questions: pd.DataFrame) -> dict:
    overlap = chunk_size // 6
    chunks = make_chunks(load_documents(), chunk_size, overlap)
    store = InMemoryVectorStore()
    store.add(embedder.encode([c["text"] for c in chunks]), chunks)
    retriever = Retriever(embedder, store)

    hit1 = hit3 = 0
    reciprocal_ranks = []
    for question, expected in zip(questions["question"], questions["expected_doc_id"]):
        hits = retriever.retrieve(question, k=10, min_score=-1.0)  # no cut-off: we want the full ranking
        ranked_docs = []
        for hit in hits:  # keep the first appearance of each document
            if hit["doc_id"] not in ranked_docs:
                ranked_docs.append(hit["doc_id"])
        rank = ranked_docs.index(expected) + 1 if expected in ranked_docs else None
        hit1 += rank == 1
        hit3 += rank is not None and rank <= 3
        reciprocal_ranks.append(1 / rank if rank else 0.0)

    n = len(questions)
    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunks": len(chunks),
        "hit@1": round(hit1 / n, 3),
        "hit@3": round(hit3 / n, 3),
        "mrr": round(sum(reciprocal_ranks) / n, 3),
    }


def main() -> None:
    questions = pd.read_csv(config.RAG_EVAL_CSV)
    corpus = [c["text"] for c in make_chunks(load_documents(), 120, 20)] + load_seed()["message"].tolist()
    embedder = get_embedder(corpus)
    print(f"embedder: {embedder.kind}, questions: {len(questions)}")

    rows = [evaluate(embedder, size, questions) for size in CHUNK_SIZES]
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.REPORTS_DIR / "eval_rag_chunk_sizes.csv", index=False)
    (config.REPORTS_DIR / "eval_rag_meta.json").write_text(
        json.dumps({"embedder": embedder.kind, "questions": len(questions)})
    )


if __name__ == "__main__":
    main()
