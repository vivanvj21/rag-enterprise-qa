"""
Component tests for RAG pipeline.

These tests validate the core pipeline pieces without depending on external
model downloads, API keys, or package installation as an editable module.
"""

import sys
import traceback
from pathlib import Path

# Allow running this file directly from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class DeterministicTestEmbedder:
    """Small deterministic embedder used to keep component tests offline."""

    def __init__(self, dim=384):
        self.dim = dim

    def embed(self, texts):
        import numpy as np

        vectors = []
        for text in texts:
            vector = np.zeros(self.dim, dtype="float32")
            for index, byte in enumerate(text.encode("utf-8")):
                vector[index % self.dim] += float(byte)
            vectors.append(vector)
        return np.vstack(vectors)

    def embed_query(self, query):
        return self.embed([query])[0]


def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")

    try:
        import os
        import pickle
        import time
        from typing import Dict, List, Optional, Tuple

        import numpy as np
        from rank_bm25 import BM25Okapi

        # Test optional imports
        try:
            from unstructured.partition.auto import partition
            unstructured_available = True
        except ImportError:
            unstructured_available = False

        try:
            from sentence_transformers import SentenceTransformer
            sentence_transformers_available = True
        except ImportError:
            sentence_transformers_available = False

        print("  Basic imports: OK")
        print(f"  Unstructured available: {unstructured_available}")
        print(f"  Sentence Transformers available: {sentence_transformers_available}")
        return True

    except Exception as e:
        print(f"  Import failed: {e}")
        traceback.print_exc()
        return False


def test_document_loading():
    """Test document loading functionality."""
    print("Testing document loading...")

    try:
        from rag_pipeline import load_documents

        docs = load_documents("data/documents")
        print(f"  Loaded {len(docs)} documents")

        if len(docs) > 0:
            print(f"  First document: {docs[0]['source']} ({len(docs[0]['text'])} chars)")
            return True
        else:
            print("  No documents loaded")
            return False

    except Exception as e:
        print(f"  Document loading failed: {e}")
        traceback.print_exc()
        return False


def test_chunking():
    """Test text chunking functionality."""
    print("Testing text chunking...")

    try:
        from rag_pipeline import build_chunks, chunk_text

        # Test basic chunking
        test_text = "This is a test sentence. " * 50  # ~250 words
        chunks = chunk_text(test_text, chunk_size=100, overlap=20)
        print(f"  Text chunking: {len(chunks)} chunks created")

        # Test document chunking
        test_docs = [{"source": "test.txt", "text": test_text}]
        chunked_docs = build_chunks(test_docs, chunk_size=100, overlap=20)
        print(f"  Document chunking: {len(chunked_docs)} chunks created")

        return len(chunks) == len(chunked_docs) and len(chunks) > 0
    except Exception as e:
        print(f"  Chunking failed: {e}")
        traceback.print_exc()
        return False


def test_embeddings():
    """Test embedding-compatible behavior without network-dependent downloads."""
    print("Testing embeddings...")

    try:
        embedder = DeterministicTestEmbedder()
        test_texts = ["Hello world", "This is a test"]
        embeddings = embedder.embed(test_texts)
        print(f"  Embeddings generated: shape {embeddings.shape}")

        query_embedding = embedder.embed_query("test query")
        print(f"  Query embedding generated: shape {query_embedding.shape}")

        return embeddings.shape == (2, 384) and query_embedding.shape == (384,)
    except Exception as e:
        print(f"  Embeddings failed: {e}")
        traceback.print_exc()
        return False


def test_vector_store():
    """Test FAISS vector store functionality."""
    print("Testing vector store...")

    try:
        from rag_pipeline import FAISSVectorStore

        # Create a small test index
        dimension = 384  # all-MiniLM-L6-v2 dimension
        store = FAISSVectorStore(dimension)

        # Create some test data
        texts = ["Hello world", "Machine learning is great", "RAG systems are powerful"]
        embedder = DeterministicTestEmbedder(dim=dimension)
        embeddings = embedder.embed(texts)

        # Add to store
        chunks = [
            {"source": "doc1.txt", "chunk_id": 0, "text": texts[0]},
            {"source": "doc2.txt", "chunk_id": 0, "text": texts[1]},
            {"source": "doc3.txt", "chunk_id": 0, "text": texts[2]},
        ]
        store.add(chunks, embeddings)

        # Build BM25 index and perform hybrid retrieval.
        store.create_bm25()
        results = store.search(embedder.embed_query("RAG systems"), "RAG systems", top_k=2)

        print(f"  Vector store created with {store.index.ntotal} vectors")
        print(f"  Search returned {len(results)} results")
        return store.index.ntotal == 3 and len(results) == 2
    except Exception as e:
        print(f"  Vector store failed: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 50)
    print("RAG Pipeline Component Tests")
    print("=" * 50)

    tests = [
        test_imports,
        test_document_loading,
        test_chunking,
        test_embeddings,
        test_vector_store,
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1
        print()  # Add spacing between tests

    print("=" * 50)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("ALL TESTS PASSED!")
        return 0
    else:
        print("SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
