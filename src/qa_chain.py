"""
qa_chain.py
Connects the FAISS retrieval layer to an LLM (Claude via Anthropic API).
Builds the prompt, calls the API, and returns a structured answer with sources.
"""

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
MODEL = "claude-opus-4-5"
MAX_TOKENS = 1024


# ─── Prompt Builder ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a supply chain and retail operations assistant for RetailCo India.
You answer questions strictly based on the provided context from internal documents.

Rules:
- Only use information explicitly stated in the context.
- If the context does not contain enough information to answer, say so clearly.
- Be concise and cite the document source when referencing specific facts.
- Do not hallucinate numbers, policies, or names not present in the context.
- Format numbers and percentages exactly as they appear in the documents."""


def build_prompt(query: str, context: str) -> str:
    return f"""Context from internal documents:

{context}

---

Question: {query}

Answer based only on the context above. Cite source document names where relevant."""


# ─── LLM Call ─────────────────────────────────────────────────────────────────

def call_llm(prompt: str, system: str = SYSTEM_PROMPT) -> Dict:
    """Call Anthropic Claude API and return response + token usage."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        t0 = time.time()
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        latency = round((time.time() - t0) * 1000)

        return {
            "answer": response.content[0].text,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "llm_latency_ms": latency,
        }

    except ImportError:
        # Fallback mock for testing without API key
        return {
            "answer": "[MOCK] LLM not available — install anthropic and set ANTHROPIC_API_KEY.",
            "input_tokens": 0,
            "output_tokens": 0,
            "llm_latency_ms": 0,
        }
    except Exception as e:
        return {
            "answer": f"[ERROR] LLM call failed: {str(e)}",
            "input_tokens": 0,
            "output_tokens": 0,
            "llm_latency_ms": 0,
        }


# ─── Full QA Chain ─────────────────────────────────────────────────────────────

def answer_query(
    query: str,
    store,
    embedder,
    top_k: int = 5,
) -> Dict:
    """
    End-to-end: retrieve → build prompt → call LLM → return answer with metadata.
    """
    from rag_pipeline import retrieve, format_context

    # Retrieval
    chunks, retrieval_latency_ms = retrieve(query, store, embedder, top_k=top_k)
    context = format_context(chunks)

    # LLM call
    prompt = build_prompt(query, context)
    llm_result = call_llm(prompt)

    # Sources
    sources = list({c["source"] for c in chunks})

    return {
        "query": query,
        "answer": llm_result["answer"],
        "sources": sources,
        "retrieval_latency_ms": retrieval_latency_ms,
        "llm_latency_ms": llm_result["llm_latency_ms"],
        "total_latency_ms": retrieval_latency_ms + llm_result["llm_latency_ms"],
        "input_tokens": llm_result["input_tokens"],
        "output_tokens": llm_result["output_tokens"],
        "top_chunks": [
            {"source": c["source"], "score": c["score"], "snippet": c["text"][:200]}
            for c in chunks
        ],
    }


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from rag_pipeline import load_index

    INDEX_PATH = str(Path(__file__).parent.parent / "data" / "faiss_index")
    store, embedder = load_index(INDEX_PATH)

    print("RetailCo Enterprise Q&A — Type 'exit' to quit\n")
    while True:
        query = input("Your question: ").strip()
        if query.lower() in ("exit", "quit", "q"):
            break
        if not query:
            continue

        result = answer_query(query, store, embedder)
        print(f"\nAnswer:\n{result['answer']}")
        print(f"\nSources: {', '.join(result['sources'])}")
        print(f"Total latency: {result['total_latency_ms']}ms\n")
        print("─" * 60)
