"""
Component tests for RAG pipeline
Tests individual components to ensure they work correctly
"""

import sys
import traceback

def test_imports():
    """Test that all required modules can be imported"""
    print("Testing imports...")

    try:
        import os
        import time
        import pickle
        import numpy as np
        from pathlib import Path
        from typing import List, Dict, Tuple, Optional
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
    """Test document loading functionality"""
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
    """Test text chunking functionality"""
    print("Testing text chunking...")

    try:
        from rag_pipeline import chunk_text, build_chunks

        # Test basic chunking
        test_text = "This is a test sentence. " * 50  # ~1000 characters
        chunks = chunk_text(test_text, chunk_size=100, overlap=20)
        print(f"  Text chunking: {len(chunks)} chunks created")

        # Test document chunking
        test_docs = [{"source": "test.txt", "text": test_text}]
        chunked_docs = build_chunks(test_docs, chunk_size=100, overlap=20)
        print(f"  Document chunking: {len(chunked_docs)} chunks created")

        return True
    except Exception as e:
        print(f"  Chunking failed: {e}")
        traceback.print_exc()
        return False

def test_embeddings():
    """Test embedding functionality"""
    print("Testing embeddings...")

    try:
        from rag_pipeline import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder()
        test_texts = ["Hello world", "This is a test"]
        embeddings = embedder.embed(test_texts)
        print(f"  Embeddings generated: shape {embeddings.shape}")

        query_embedding = embedder.embed_query("test query")
        print(f"  Query embedding generated: shape {query_embedding.shape}")

        return True
    except Exception as e:
        print(f"  Embeddings failed: {e}")
        traceback.print_exc()
        return False

def test_vector_store():
    """Test FAISS vector store functionality"""
    print("Testing vector store...")

    try:
        from rag_pipeline import FAISSVectorSentenceTransformerEmbedder
        import numpy as np

        # Create a small test index
        dimension = 384  # all-MiniLM-L6-v2 dimension
        store = FAISSVectorStore(dimension)

        # Create some test data
        texts = ["Hello world", "Machine learning is great", "RAG systems are powerful"]
        embedder = SentenceTransformerEmbedder()
        embeddings = embedder.embed(texts)

        # Add to store
        chunks = [
            {"source": "doc1.txt", "text": texts[0]},
            {"source": "doc2.txt", "text": texts[1]},
            {"source": "doc3.txt", "text": texts[2]}
        ]
        store.add(chunks, embeddings)

        # Build BM25 index
        store.create_bm25()

        print(f"  Vector store created with {store.index.ntotal} vectors")
        return True
    except Exception as e:
        print(f"  Vector store failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("=" * 50)
    print("RAG Pipeline Component Tests")
    print("=" * 50)

    tests = [
        test_imports,
        test_document_loading,
        test_chunking,
        test_embeddings,
        test_vector_store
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