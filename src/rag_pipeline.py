"""
rag_pipeline.py
Core RAG pipeline: document ingestion, chunking, FAISS vector store,
and retrieval. Uses sentence-transformers for embeddings (no API key needed
for embeddings; LLM call is made to Claude/GPT API separately).
"""

import os
import json
import time
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple

# ─── Chunking ─────────────────────────────────────────────────────────────────

def load_documents(docs_dir: str) -> List[Dict]:
    """Load all .txt documents from a directory."""
    docs = []
    for path in Path(docs_dir).glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.name, "text": text})
    print(f"Loaded {len(docs)} documents from {docs_dir}")
    return docs


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> List[str]:
    """
    Split text into overlapping chunks by word count.
    overlap helps preserve context across chunk boundaries.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


def build_chunks(docs: List[Dict], chunk_size: int = 500, overlap: int = 80) -> List[Dict]:
    """Chunk all documents and attach metadata."""
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["text"], chunk_size, overlap)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "source": doc["source"],
                "chunk_id": i,
                "text": chunk,
            })
    print(f"Created {len(all_chunks)} chunks across {len(docs)} documents")
    return all_chunks


# ─── Embeddings (TF-IDF based — no external API needed) ───────────────────────

class TFIDFEmbedder:
    """
    Lightweight TF-IDF based embedder for local use.
    In production, replace with SentenceTransformer or Vertex AI embeddings.
    """

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.fitted = False

    def fit(self, texts: List[str]):
        self.vectorizer.fit(texts)
        self.fitted = True

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Call fit() before embed()")
        return self.vectorizer.transform(texts).toarray().astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query])[0]


# ─── FAISS Vector Store ────────────────────────────────────────────────────────

class FAISSVectorStore:
    """
    Wraps FAISS flat index for similarity search.
    Stores chunk metadata alongside vectors.
    """

    def __init__(self, dim: int):
        import faiss
        self.index = faiss.IndexFlatIP(dim)  # Inner product (cosine after normalization)
        self.chunks: List[Dict] = []
        self.dim = dim

    def _normalize(self, vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10
        return vecs / norms

    def add(self, chunks: List[Dict], embeddings: np.ndarray):
        embeddings = self._normalize(embeddings)
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        print(f"Indexed {len(chunks)} chunks into FAISS (total: {self.index.ntotal})")

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Dict]:
        query_vec = self._normalize(query_vec.reshape(1, -1))
        scores, indices = self.index.search(query_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append({
                **self.chunks[idx],
                "score": float(score),
            })
        return results

    def save(self, path: str):
        import faiss
        faiss.write_index(self.index, str(path) + ".faiss")
        with open(str(path) + "_chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(cls, path: str, dim: int) -> "FAISSVectorStore":
        import faiss
        store = cls(dim)
        store.index = faiss.read_index(str(path) + ".faiss")
        with open(str(path) + "_chunks.pkl", "rb") as f:
            store.chunks = pickle.load(f)
        return store


# ─── Full Ingestion Pipeline ───────────────────────────────────────────────────

def build_index(docs_dir: str, index_path: str) -> Tuple[FAISSVectorStore, TFIDFEmbedder]:
    docs = load_documents(docs_dir)
    chunks = build_chunks(docs)

    texts = [c["text"] for c in chunks]
    embedder = TFIDFEmbedder()
    embedder.fit(texts)
    embeddings = embedder.embed(texts)

    store = FAISSVectorStore(dim=embeddings.shape[1])
    store.add(chunks, embeddings)
    store.save(index_path)

    with open(index_path + "_embedder.pkl", "wb") as f:
        pickle.dump(embedder, f)

    print(f"Index saved to {index_path}")
    return store, embedder


def load_index(index_path: str) -> Tuple[FAISSVectorStore, TFIDFEmbedder]:
    with open(index_path + "_embedder.pkl", "rb") as f:
        embedder = pickle.load(f)
    dim = len(embedder.embed(["test"])[0])
    store = FAISSVectorStore.load(index_path, dim)
    return store, embedder


# ─── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(query: str, store: FAISSVectorStore, embedder: TFIDFEmbedder,
             top_k: int = 5) -> List[Dict]:
    t0 = time.time()
    query_vec = embedder.embed_query(query)
    results = store.search(query_vec, top_k=top_k)
    latency = round((time.time() - t0) * 1000, 1)
    return results, latency


def format_context(chunks: List[Dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(
            f"[Chunk {i} | Source: {c['source']} | Score: {c['score']:.3f}]\n{c['text']}"
        )
    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    DOCS_DIR = str(Path(__file__).parent.parent / "data" / "documents")
    INDEX_PATH = str(Path(__file__).parent.parent / "data" / "faiss_index")

    store, embedder = build_index(DOCS_DIR, INDEX_PATH)

    # Quick retrieval test
    test_queries = [
        "What is the reorder point formula?",
        "What are the payment terms for Tier-1 vendors?",
        "How did beverages perform in Q3?",
    ]
    for q in test_queries:
        results, latency = retrieve(q, store, embedder, top_k=3)
        print(f"\nQuery: {q}")
        print(f"Latency: {latency}ms | Top result: {results[0]['source']} (score: {results[0]['score']:.3f})")
        print(f"Snippet: {results[0]['text'][:200]}...")
