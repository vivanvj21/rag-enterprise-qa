"""
evaluation.py
LLM evaluation framework tracking faithfulness, answer relevancy, and
context recall — inspired by RAGAS. Runs a set of golden QA pairs against
the pipeline and produces a metrics report.
"""

import json
import time
from pathlib import Path
from typing import List, Dict

# Import rag_pipeline to ensure classes are available for type hints
import rag_pipeline
from rag_pipeline import FAISSVectorStore, SentenceTransformerEmbedder


# ─── Golden QA Dataset ────────────────────────────────────────────────────────

GOLDEN_QA = [
    {
        "query": "What is the reorder point formula?",
        "expected_keywords": ["average daily demand", "lead time", "safety stock"],
        "source": "supply_chain_operations_manual.txt",
    },
    {
        "query": "What is the fill rate target for Class A SKUs?",
        "expected_keywords": ["98.5%"],
        "source": "supply_chain_operations_manual.txt",
    },
    {
        "query": "What are the payment terms for Tier-1 vendors?",
        "expected_keywords": ["net 30", "30 days"],
        "source": "vendor_sla_policy.txt",
    },
    {
        "query": "What was the Q3 FY24 revenue?",
        "expected_keywords": ["842", "crore"],
        "source": "q3_retail_analytics_report.txt",
    },
    {
        "query": "How did the beverages category perform in Q3?",
        "expected_keywords": ["214", "23%", "mango"],
        "source": "q3_retail_analytics_report.txt",
    },
    {
        "query": "What happens if a vendor is on PIP for two consecutive quarters?",
        "expected_keywords": ["de-listed", "delisted"],
        "source": "supply_chain_operations_manual.txt",
    },
    {
        "query": "What is the shelf life requirement for food products?",
        "expected_keywords": ["70%", "shelf life"],
        "source": "vendor_sla_policy.txt",
    },
    {
        "query": "What is the warehouse pick accuracy target?",
        "expected_keywords": ["99.8%"],
        "source": "supply_chain_operations_manual.txt",
    },
]


# ─── Metric Calculators ────────────────────────────────────────────────────────

def context_recall(chunks: List[Dict], expected_source: str) -> float:
    """Did the retriever return the correct source document?"""
    sources = [c["source"] for c in chunks]
    return 1.0 if expected_source in sources else 0.0


def answer_relevancy(answer: str, query: str) -> float:
    """
    Simple heuristic: checks if key query terms appear in the answer.
    In production, replace with embedding cosine similarity.
    """
    query_words = set(query.lower().split())
    stop_words = {"what", "is", "the", "a", "an", "for", "how", "did", "does", "are", "were"}
    content_words = query_words - stop_words
    if not content_words:
        return 1.0
    answer_lower = answer.lower()
    hits = sum(1 for w in content_words if w in answer_lower)
    return round(hits / len(content_words), 3)


def faithfulness(answer: str, expected_keywords: List[str]) -> float:
    """
    Checks if the answer contains expected factual keywords from the source doc.
    Proxy for grounded generation.
    """
    answer_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return round(hits / len(expected_keywords), 3)


# ─── Evaluation Runner ─────────────────────────────────────────────────────────

def run_evaluation(store, embedder, use_llm: bool = False) -> Dict:
    """
    Run all golden QA pairs through retrieval (and optionally LLM).
    Returns per-question metrics and aggregate scores.
    """
    from rag_pipeline import retrieve

    results = []
    for qa in GOLDEN_QA:
        query = qa["query"]
        chunks, latency_ms = retrieve(query, store, embedder, top_k=5)

        cr = context_recall(chunks, qa["source"])

        if use_llm:
            from qa_chain import answer_query
            result = answer_query(query, store, embedder)
            answer = result["answer"]
            llm_latency = result["llm_latency_ms"]
        else:
            # Use top chunk text as mock answer for offline eval
            answer = chunks[0]["text"] if chunks else ""
            llm_latency = 0

        ar = answer_relevancy(answer, query)
        f = faithfulness(answer, qa["expected_keywords"])

        results.append({
            "query": query,
            "context_recall": cr,
            "answer_relevancy": ar,
            "faithfulness": f,
            "retrieval_latency_ms": latency_ms,
            "llm_latency_ms": llm_latency,
            "top_source": chunks[0]["source"] if chunks else "N/A",
            "expected_source": qa["source"],
        })

    # Aggregate
    avg_cr = round(sum(r["context_recall"] for r in results) / len(results), 3)
    avg_ar = round(sum(r["answer_relevancy"] for r in results) / len(results), 3)
    avg_f = round(sum(r["faithfulness"] for r in results) / len(results), 3)
    avg_latency = round(sum(r["retrieval_latency_ms"] for r in results) / len(results), 1)

    report = {
        "summary": {
            "context_recall": avg_cr,
            "answer_relevancy": avg_ar,
            "faithfulness": avg_f,
            "avg_retrieval_latency_ms": avg_latency,
            "n_questions": len(results),
        },
        "per_question": results,
    }
    return report


def print_report(report: Dict):
    s = report["summary"]
    print("\n" + "═" * 55)
    print("  RAGAS-Style Evaluation Report")
    print("═" * 55)
    print(f"  Questions evaluated : {s['n_questions']}")
    print(f"  Context Recall      : {s['context_recall'] * 100:.1f}%")
    print(f"  Answer Relevancy    : {s['answer_relevancy'] * 100:.1f}%")
    print(f"  Faithfulness        : {s['faithfulness'] * 100:.1f}%")
    print(f"  Avg Retrieval Latency: {s['avg_retrieval_latency_ms']} ms")
    print("═" * 55)
    print("\nPer-Question Breakdown:")
    for r in report["per_question"]:
        status = "✓" if r["context_recall"] == 1.0 else "✗"
        print(f"  [{status}] {r['query'][:55]:<55} CR={r['context_recall']:.2f} AR={r['answer_relevancy']:.2f} F={r['faithfulness']:.2f}")


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from rag_pipeline import FAISSVectorStore, SentenceTransformerEmbedder

    INDEX_PATH = str(Path(__file__).parent.parent / "data" / "faiss_index")
    # Create embedder without pickle
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embedder = SentenceTransformerEmbedder(model_name=model_name)
    # Determine dimension by embedding a test string
    dim = len(embedder.embed(["test"])[0])
    store = FAISSVectorStore.load(INDEX_PATH, dim)

    report = run_evaluation(store, embedder, use_llm=False)
    print_report(report)

    # Save report
    eval_dir = Path(__file__).parent.parent / "evaluation"
    eval_dir.mkdir(exist_ok=True)
    with open(eval_dir / "eval_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull report saved to evaluation/eval_report.json")
