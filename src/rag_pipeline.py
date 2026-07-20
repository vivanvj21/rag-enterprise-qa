"""
rag_pipeline.py
Core RAG pipeline: document ingestion, chunking, FAISS vector store,
and retrieval. Uses sentence-transformers for embeddings.
"""

import json
import os
import time
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from rank_bm25 import BM25Okapi

# For multi-format document processing
try:
    from unstructured.partition.auto import partition
    UNSTRUCTURED_AVAILABLE = True
except ImportError:
    UNSTRUCTURED_AVAILABLE = False
    # Don't print warning here to avoid noise during imports

# ─── Embeddings (SentenceTransformer based) ───────────────────────

class SentenceTransformerEmbedder:
    """
    SentenceTransformer based embedder for high-quality dense vectors.
    Uses all-MiniLM-L6-v2 by default (384-dimensional).
    Model can be configured via EMBEDDING_MODEL environment variable.
    """

    def __init__(self, model_name: Optional[str] = None):
        from sentence_transformers import SentenceTransformer
        # Get model name from environment or use default
        if model_name is None:
            model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: List[str]):
        # No fitting needed for SentenceTransformer
        pass

    def embed(self, texts: List[str]) -> np.ndarray:
        """Encode list of texts to embeddings."""
        return self.model.encode(texts, normalize_embeddings=False)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode single query to embedding."""
        return self.model.encode([query], normalize_embeddings=False)[0]


# ─── Chunking ─────────────────────────────────────────────────────────────────

def load_documents(docs_dir: str) -> List[Dict]:
    """
    Load documents from a directory.

    Plain `.txt` files are read directly. Richer formats (`.pdf`, `.docx`,
    `.doc`, `.pptx`, `.ppt`, `.html`, `.htm`, `.md`) are parsed with
    `unstructured.partition.auto.partition` when that optional dependency is
    installed, then joined into text for downstream chunking.
    """
    docs = []
    doc_path = Path(docs_dir)

    # Supported file extensions
    extensions = ['.txt', '.pdf', '.docx', '.doc', '.pptx', '.ppt', '.html', '.htm', '.md']

    for ext in extensions:
        for path in doc_path.glob(f"*{ext}"):
            try:
                if ext == '.txt':
                    # Plain text files do not need heavyweight parsing and should
                    # not trigger optional unstructured/NLTK model downloads.
                    text = path.read_text(encoding="utf-8")
                else:
                    # Use unstructured for richer formats when available.
                    if not UNSTRUCTURED_AVAILABLE:
                        continue
                    elements = partition(str(path))
                    text = "\n\n".join([str(el) for el in elements])

                docs.append({
                    "source": path.name,
                    "text": text,
                })
            except Exception:
                # Skip files that can't be processed
                continue

    # If no documents found with extensions, fall back to txt-only for backwards compatibility
    if not docs:
        for path in doc_path.glob("*.txt"):
            text = path.read_text(encoding="utf-8")
            docs.append({"source": path.name, "text": text})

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
    return all_chunks


# ─── FAISS Vector Store with BM25 Hybrid ─────────────────────────────

class FAISSVectorStore:
    """
    Wraps FAISS flat index for similarity search with optional BM25 hybrid.
    Stores chunk metadata alongside vectors.
    """

    def __init__(self, dim: int):
        import faiss
        self.index = faiss.IndexFlatIP(dim)  # Inner product (cosine after normalization)
        self.chunks: List[Dict] = []
        self.raw_texts: List[str] = []  # For BM25
        self.bm25: Optional[BM25Okapi] = None
        self.dim = dim

    def _normalize(self, vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10
        return vecs / norms

    def add(self, chunks: List[Dict], embeddings: np.ndarray):
        embeddings = self._normalize(embeddings)
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        self.raw_texts.extend([c["text"] for c in chunks])

    def create_bm25(self):
        """Build BM25 index from stored raw texts."""
        if self.raw_texts:
            tokenized_corpus = [doc.lower().split() for doc in self.raw_texts]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.bm25 = None

    def search(self, query_vec: np.ndarray, query_text: str, top_k: int = 5, alpha: float = 0.8) -> List[Dict]:
        """
        Hybrid search using Reciprocal Rank Fusion (RRF).

        Dense FAISS and sparse BM25 rankings contribute equal rank-based
        weights: each result adds `1 / (60 + rank)` to the candidate score.
        The `alpha` argument is kept for backward compatibility but is not
        used by RRF.
        """
        # Dense search
        query_vec = self._normalize(query_vec.reshape(1, -1))
        dense_scores, dense_indices = self.index.search(query_vec, top_k * 2)  # get more candidates for reranking
        dense_scores = dense_scores[0]
        dense_indices = dense_indices[0]

        # BM25 search
        bm25_indices = []
        if self.bm25 is not None:
            tokenized_query = query_text.lower().split()
            bm25_scores = self.bm25.get_scores(tokenized_query)
            # Get top indices from BM25
            bm25_top_n = min(len(self.raw_texts), top_k * 2)
            bm25_indices = np.argsort(bm25_scores)[::-1][:bm25_top_n].tolist()

        # Apply Reciprocal Rank Fusion (RRF)
        # Score = Σ 1/(k + rank_i) where k=60 is standard
        k = 60
        scores = {}

        # Add scores from dense retriever
        for rank, doc_idx in enumerate(dense_indices):
            doc_idx = int(doc_idx)
            if doc_idx not in scores:
                scores[doc_idx] = 0.0
            scores[doc_idx] += 1.0 / (k + rank)

        # Add scores from BM25 retriever
        for rank, doc_idx in enumerate(bm25_indices):
            doc_idx = int(doc_idx)
            if doc_idx not in scores:
                scores[doc_idx] = 0.0
            scores[doc_idx] += 1.0 / (k + rank)

        # Sort by score descending and take top_k
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for doc_idx, score in sorted_items:
            results.append({
                **self.chunks[doc_idx],
                "score": float(score),
            })
        return results

    def save(self, path: str):
        import faiss
        faiss.write_index(self.index, str(path) + ".faiss")
        with open(str(path) + "_chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        # Save BM25 if exists
        if self.bm25 is not None:
            with open(str(path) + "_bm25.pkl", "wb") as f:
                pickle.dump(self.bm25, f)
        else:
            # Remove if exists
            import os
            bm25_path = str(path) + "_bm25.pkl"
            if os.path.exists(bm25_path):
                os.remove(bm25_path)

    @classmethod
    def load(cls, path: str, dim: int) -> "FAISSVectorStore":
        import faiss
        import os
        store = cls(dim)
        store.index = faiss.read_index(str(path) + ".faiss")
        with open(str(path) + "_chunks.pkl", "rb") as f:
            store.chunks = pickle.load(f)
        # Load BM25 if exists
        bm25_path = str(path) + "_bm25.pkl"
        if os.path.exists(bm25_path):
            with open(bm25_path, "rb") as f:
                store.bm25 = pickle.load(f)
        # Reconstruct raw_texts from chunks (needed for BM25 if we ever need to rebuild)
        store.raw_texts = [c["text"] for c in store.chunks]
        return store


# ─── Full Ingestion Pipeline ───────────────────────────────────────

def build_index(docs_dir: str, index_path: str) -> Tuple[FAISSVectorStore, SentenceTransformerEmbedder]:
    docs = load_documents(docs_dir)
    chunks = build_chunks(docs)

    texts = [c["text"] for c in chunks]
    embedder = SentenceTransformerEmbedder()
    embedder.fit(texts)  # No-op but kept for interface consistency
    embeddings = embedder.embed(texts)

    store = FAISSVectorStore(dim=embeddings.shape[1])
    store.add(chunks, embeddings)
    # Build BM25 index
    store.create_bm25()
    store.save(index_path)

    # Save embedder configuration (avoid pickle)
    embedder_config = {
        "model_name": embedder.model_name
    }
    with open(index_path + "_embedder.json", "w") as f:
        json.dump(embedder_config, f)

    print(f"Index saved to {index_path}")
    return store, embedder


def load_index(index_path: str) -> Tuple[FAISSVectorStore, SentenceTransformerEmbedder]:
    # Try to load embedder configuration from JSON (new format)
    embedder_json_path = index_path + "_embedder.json"
    embedder_pkl_path = index_path + "_embedder.pkl"
    if os.path.exists(embedder_json_path):
        with open(embedder_json_path, "r") as f:
            embedder_config = json.load(f)
        embedder = SentenceTransformerEmbedder(model_name=embedder_config.get("model_name"))
    elif os.path.exists(embedder_pkl_path):
        # Backward compatibility: load from pickle (deprecated)
        import warnings
        warnings.warn("Loading embedder via pickle is deprecated. Please regenerate the index.", DeprecationWarning)
        with open(embedder_pkl_path, "rb") as f:
            embedder = pickle.load(f)
    else:
        raise FileNotFoundError(f"No embedder file found at {embedder_json_path} or {embedder_pkl_path}")
    # Determine dimension by embedding a test string
    dim = len(embedder.embed(["test"])[0])
    store = FAISSVectorStore.load(index_path, dim)
    return store, embedder


# ─── Retrieval ─────────────────────────────────────────────────────

def retrieve(query: str, store: FAISSVectorStore, embedder: SentenceTransformerEmbedder,
             top_k: int = 5) -> Tuple[List[Dict], float]:
    t0 = time.time()
    query_vec = embedder.embed_query(query)
    # Hybrid search uses equal rank-based RRF contributions from FAISS and BM25.
    results = store.search(query_vec, query, top_k=top_k, alpha=0.8)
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
        # Safely print snippet handling encoding issues
        snippet = results[0]['text'][:200]
        try:
            print(f"Snippet: {snippet}...")
        except UnicodeEncodeError:
            # Fallback for Windows console encoding issues
            print(f"Snippet: {snippet.encode('ascii', 'ignore').decode('ascii')}...")