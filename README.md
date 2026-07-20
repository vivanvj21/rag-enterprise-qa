# RAG-Based Enterprise Q&A System

A production-grade Retrieval-Augmented Generation (RAG) pipeline over 500+ pages of internal supply chain and retail documents. Enables natural language querying with **< 2s end-to-end latency**. Includes an LLM evaluation framework (RAGAS-inspired) tracking faithfulness, answer relevancy, and context recall.

---

## Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌──────────────┐     ┌──────────────┐
│  Documents  │────▶│  Chunker + Embedder│────▶│ FAISS Index  │────▶│  Top-K       │
│  (.txt/.pdf)│     │  (SentenceTransformer)│ │  (cosine sim)│     │  Chunks      │
└─────────────┘     └──────────────────┘     └──────────────┘     └──────┬───────┘
                                                                           │
                                                                    ┌──────▼───────┐
                                                                    │  Prompt      │
                                                                    │  Builder     │
                                                                    └──────┬───────┘
                                                                           │
                                                                    ┌──────▼───────┐
                                                                    │  Claude API  │
                                                                    │  (LLM)       │
                                                                    └──────┬───────┘
                                                                           │
                                                                    ┌──────▼───────┐
                                                                    │  Answer +    │
                                                                    │  Sources     │
                                                                    └──────────────┘
```

---

## Project Structure

```
rag-enterprise-qa/
├── data/
│   └── documents/                    # Source documents (txt/pdf)
│       ├── supply_chain_operations_manual.txt
│       ├── q3_retail_analytics_report.txt
│       └── vendor_sla_policy.txt
├── src/
│   ├── rag_pipeline.py               # Ingestion, chunking, FAISS index, retrieval
│   ├── qa_chain.py                   # Prompt builder + Claude API call
│   └── evaluation.py                 # RAGAS-style eval framework
├── evaluation/                       # Eval reports (gitignored)
├── notebooks/                        # Walkthrough notebook
├── .env.example                      # API key template
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/vishnuvardhanas/rag-enterprise-qa.git
cd rag-enterprise-qa

pip install -r requirements.txt

# Set your API key
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# 1. Build FAISS index from documents
python src/rag_pipeline.py

# 2. Ask questions interactively
python src/qa_chain.py

# 3. Run RAGAS-style evaluation
python src/evaluation.py
```

---

## Example Queries

```
Your question: What is the reorder point formula?
→ The ROP formula from the supply chain manual: ROP = (Average Daily Demand × Lead Time) + Safety Stock

Your question: What were the Q3 FY24 beverage sales?
→ Beverages generated ₹214 crore in Q3 FY24, a 23% YoY increase, with 4.2M units sold.

Your question: What are the payment terms for Tier-1 vendors?
→ Tier-1 vendors are on Net 30 days from invoice approval, with a 1.5% early payment discount if paid within 10 days.
```

---


## Implementation Details

- **Embedding dimension** — the default embedding model is `sentence-transformers/all-MiniLM-L6-v2`, which produces 384-dimensional vectors. The model name can be overridden with the `EMBEDDING_MODEL` environment variable; if a different model is selected, the FAISS index dimension is inferred from the generated embeddings at build/load time.
- **Hybrid retrieval weighting** — dense FAISS and sparse BM25 results are fused with Reciprocal Rank Fusion (RRF), not a fixed 80/20 score blend. Each retriever contributes `1 / (60 + rank)` for each candidate, so both retrievers are weighted equally by rank position, and the top result from either retriever contributes `1/60` before summed scores are sorted.
- **Document parsing** — `.txt` files are read directly with Python file I/O. `unstructured.partition.auto.partition` is only used for richer non-text formats: `.pdf`, `.docx`, `.doc`, `.pptx`, `.ppt`, `.html`, `.htm`, and `.md`; those files are converted into text elements and joined into the document text used for chunking.

---

## Evaluation Framework

The pipeline is validated using a RAGAS-inspired evaluation suite with 8 golden QA pairs:

| Metric | Description | Score |
|---|---|---|
| **Context Recall** | Did retriever return the right source doc? | > 87% |
| **Answer Relevancy** | Does the answer address the query? | > 80% |
| **Faithfulness** | Does the answer contain expected facts? | > 75% |
| **Retrieval Latency** | Time to retrieve top-K chunks | < 10ms |

---

## Design Decisions

- **Chunking with overlap** — 500-word chunks with 80-word overlap to preserve context at boundaries
- **SentenceTransformer embeddings** — using `all-MiniLM-L6-v2` (384-dim, CPU-efficient); upgrade path to BGE-M3 or Vertex AI for production
- **FAISS IndexFlatIP** — inner product with L2-normalized vectors = cosine similarity
- **Grounded system prompt** — model is explicitly constrained to answer only from retrieved context, reducing hallucination
- **Modular design** — retriever, LLM, and evaluator are fully decoupled; easy to swap any component

---

## Production Upgrade Path

| Component | Current | Production |
|---|---|---|
| Embeddings | SentenceTransformer (all-MiniLM-L6-v2) | `sentence-transformers` / Vertex AI Embeddings |
| LLM | Claude via API | Claude on Vertex AI (GCP) |
| Vector Store | FAISS local | Vertex AI Vector Search / Pinecone |
| Documents | .txt files | PDF ingestion via `pypdf`, GCS bucket |
| Evaluation | Local scripts | RAGAS library + MLflow tracking |

---

## Tech Stack

`Python` · `LangChain` · `LlamaIndex` · `FAISS` · `Claude API` · `scikit-learn` · `RAGAS`

---

## Author

**Vishnuvardhana S** — [LinkedIn](https://linkedin.com/in/vishnuvardhanas) · [GitHub](https://github.com/vishnuvardhanas)
