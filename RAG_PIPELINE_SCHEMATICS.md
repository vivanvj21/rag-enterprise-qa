# Core RAG Pipeline Schematics

## 📊 Offline Indexing Pipeline (Document Processing)

```
┌─────────────────┐    ┌──────────────┐    ┌────────────────┐    ┌───────────────┐    ┌────────────────┐
│   Raw Documents │    │   Chunking   │    │ Embedding      │    │   Dense Index │    │  Sparse Index  │
│ (PDF, DOCX, TXT)│───▶│ (Token-aware)│───▶│ Service        │◀───▶│   (FAISS)     │    │   (BM25)       │
│                 │    │              │    │ (BGE-M3/MiniLM)│    └───────┬────────┘    └───────┬────────┘
└─────────────────┘    └──────────────┘    └────────────────┘            │                   │
                                                                           │                   │
                                                                           ▼                   ▼
                                                                     ┌──────────┐      ┌──────────┐
                                                                     │Metadata  │      │Metadata  │
                                                                     │Storage   │      │Storage   │
                                                                     └──────────┘      └──────────┘
                                                                           │                   │
                                                                           └─────────┬─────────┘
                                                                                     │
                                                                              ┌────────▼─────────┐
                                                                              │   Unified Index  │
                                                                              │   (FAISS + BM25  │
                                                                              │    + Metadata)   │
                                                                              └──────────────────┘
```

## 🔍 Online Query Pipeline (Real-time Retrieval)

```
┌────────────────┐    ┌──────────────────┐    ┌────────────────┐    ┌──────────────┐    ┌──────────────┐
│  User Query    │    │ Query            │    │  Embedding     │    │Hybrid Search │    │   Reranker   │
│                │───▶│ Understanding    │───▶│ Service        │───▶│(RRF Fusion)  │───▶│(Cross-encoder)│
│                │    │ (Intent/Exp)     │    │ (BGE-M3)       │    │Top 50→Top 10 │    │Top 10→Top 5  │
└────────────────┘    └──────────────────┘    └────────────────┘    └──────┬────────┘    └────────┬───────┘
                                                                           │                   │
                                                                           ▼                   ▼
                                                                     ┌──────────┐      ┌──────────┐
                                                                     │Context   │      │Source    │
                                                                     │Building  │      │Attribution│
                                                                     └──────────┘      └──────────┘
                                                                           │                   │
                                                                           └─────────┬─────────┘
                                                                                     │
                                                                              ┌────────▼─────────┐
                                                                              │  Generation      │
                                                                              │  (Claude API)    │
                                                                              └────────┬─────────┘
                                                                                     │
                                                                              ┌────────▼─────────┐
                                                                              │Response          │
                                                                              │Formatting        │
                                                                              │(w/ Citations)    │
                                                                              └──────────────────┘
```

## 📈 Evaluation & Feedback Loop

```
┌────────────────┐    ┌──────────────────┐    ┌────────────────┐
│Golden QA Set   │    │  Run Evaluation  │    │  Collect       │
│(Human + LLM)   │◀───▶│ (RAGAS Metrics)  │◀───▶│ User Feedback  │
└────────────────┘    └──────────────────┘    └────────────────┘
           │                           │                         │
           │                           ▼                         ▼
           │                 ┌──────────────────┐      ┌──────────────┐
           └─────────────────▶│  Analyze Results │      │  Update      │
                              │   (Identify Gaps)│      │  Prom/Model  │
                              └──────────┬───────┘      │              │
                                         │              └──────────────┘
                                         ▼
                                ┌────────▼─────────┐
                                │  Retrain/        │
                                │  Fine-tune Models│
                                └──────────────────┘
```

## ⚙️ Hybrid Search Fusion Mechanics (RRF)

```
For each document in candidate set:
  Score = Σ [1 / (k + rank_i)] for i in [dense_rank, bm25_rank]
  where k = 60 (standard RRF parameter)

Process:
1. Dense search: FAISS returns top N documents with scores
2. Sparse search: BM25 returns top N documents with scores  
3. Convert scores to ranks for each method
4. Apply RRF formula to get fused score
5. Sort by fused score descending
6. Take top K for reranking stage
```

## 🎯 Reranking Score Adjustment

```
Input: [query, document_passage] pairs from hybrid search (Top 50)
Process:
1. Pass each pair through cross-encoder (BGE-reranker-v2-m3)
2. Get relevance score for each pair (higher = more relevant)
3. Sort documents by cross-encoder score descending
4. Apply optional diversity filtering (MMR)
5. Return top 5 documents to generation layer
```

## 📊 Component Responsibilities Summary

### Ingestion & Processing
- **Unstructured Library**: Extract text/content from PDFs, DOCs, PPTs, HTML
- **Token-Aware Chunking**: Split text respecting model tokenizer boundaries
- **Metadata Preservation**: Track source, page, section, timestamp info

### Embedding Service
- **BGE-M3**: Generates dense, sparse, and multi-vector embeddings simultaneously
- **MiniLM Fallback**: Lightweight option for comparison baseline and edge deployment option
- **Normalization**: L2 normalize dense vectors for cosine similarity via inner product

### Retrieval Layer
- **Dense Path**: FAISS IndexFlatIP (inner product = cosine with normalized vectors)
- **Sparse Path**: BM25Okapi with optional RM3 relevance feedback
- **Fusion**: Reciprocal Rank Fusion (RRF) with k=60
- **Candidate Expansion**: Generate 2x needed candidates for better reranking input

### Reranking Layer
- **Cross-Encoder**: BGE-reranker-v2-m3 processes [query, document] pairs
- **Precision Gain**: Significantly improves relevance over bi-encoder retrieval
- **Efficiency**: Batch processing of top candidates from hybrid search

### Generation Layer
- **Claude API**: Primary LLM for answer generation
- **Prompt Engineering**: Explicit grounding instructions + citation formatting
- **Temperature Control**: Low temperature (0.1-0.3) for factual consistency
- **Token Limits**: Sufficient for detailed answers with source attribution

### Observation & Monitoring
- **Latency Tracking**: Per-component and end-to-end timing
- **Quality Metrics**: RAGAS-inspired evaluation in staging/production
- **Usage Analytics**: Query patterns, popular topics, zero-result queries
- **Safety Checks**: Input/output filtering for harmful content

These schematics show the flow of data through a production RAG system, highlighting where each Hugging Face component fits into the overall architecture and how information transforms at each stage.