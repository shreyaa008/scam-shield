"""Stage 3: where chunk embeddings live, and how we search them.

Two stores with the same interface:
  - InMemoryVectorStore: plain NumPy. The best way to understand what a vector database does.
  - ChromaVectorStore: the real thing (persistent, indexed). Choose it with VECTOR_STORE=chroma.

search(query_vector, k) returns [(similarity, item_dict), ...] with the best match first.
"""
import numpy as np

from .. import config


class InMemoryVectorStore:
    def __init__(self):
        self.vectors = None
        self.items: list[dict] = []

    def add(self, vectors, items: list[dict]) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self.items.extend(items)

    def search(self, query_vector, k: int = 3):
        if self.vectors is None:
            return []
        # vectors are unit length, so the dot product is the cosine similarity
        scores = self.vectors @ query_vector
        best = np.argsort(scores)[::-1][:k]
        return [(float(scores[i]), self.items[i]) for i in best]


class ChromaVectorStore:
    def __init__(self, path=None, name: str = "scam_kb"):
        import chromadb  # lazy import: only needed when this store is chosen

        self.client = chromadb.PersistentClient(path=str(path or config.MODELS_DIR / "chroma"))
        try:
            self.client.delete_collection(name)  # rebuild from scratch each time we start
        except Exception:
            pass
        self.collection = self.client.create_collection(name, metadata={"hnsw:space": "cosine"})

    def add(self, vectors, items: list[dict]) -> None:
        self.collection.add(
            ids=[item["chunk_id"] for item in items],
            embeddings=np.asarray(vectors, dtype=np.float32).tolist(),
            documents=[item["text"] for item in items],
            metadatas=[{k: v for k, v in item.items() if k != "text"} for item in items],
        )

    def search(self, query_vector, k: int = 3):
        result = self.collection.query(query_embeddings=[np.asarray(query_vector).tolist()], n_results=k)
        hits = []
        for distance, document, metadata in zip(
            result["distances"][0], result["documents"][0], result["metadatas"][0]
        ):
            item = dict(metadata)
            item["text"] = document
            hits.append((1.0 - float(distance), item))  # Chroma returns cosine distance
        return hits


def make_store():
    if config.VECTOR_STORE == "chroma":
        return ChromaVectorStore()
    return InMemoryVectorStore()
