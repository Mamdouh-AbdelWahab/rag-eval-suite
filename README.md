# RAG Evaluation Suite

A retrieval-augmented generation (RAG) pipeline with a structured evaluation framework for measuring both retrieval quality and answer accuracy.

## What It Does

- **Ingests** documents, splits them into overlapping chunks, and stores vector embeddings
- **Retrieves** relevant context using semantic search with query rewriting
- **Generates** answers using retrieved context + an LLM
- **Evaluates** both retrieval (MRR, nDCG, keyword coverage) and generated answers (LLM-as-judge: accuracy, completeness, relevance)

## Tech Stack

| Component | Technology | Cost |
|-----------|-----------|------|
| Embeddings | BAAI/bge-large-en-v1.5 (local) | Free |
| Query Rewrite | Gemini 3.5 Flash | Free tier |
| Answer Generation | Gemini 3.5 Flash | Free tier |
| LLM Judge | Gemini 3.5 Flash | Free tier |
| Vector DB | ChromaDB | Free |
| Chunking | LangChain RecursiveCharacterTextSplitter | Free |

## Quick Start

```bash
pip install -r requirements.txt
# Add API keys to .env (Gemini + Mistral)

python implementation/ingest.py      # Build vector store
python implementation/answer.py      # Test RAG pipeline
python evaluation/eval.py 0          # Evaluate test #0
```

## Project Structure

```
├── knowledge-base/          # 11 markdown documents
│   ├── company/              # About, culture, overview
│   ├── products/              # FairQuote, HomeShield, FleetGuard, LifeSync
│   └── contracts/             # 4 client contracts
├── implementation/
│   ├── ingest.py             # Document → chunks → embeddings
│   └── answer.py             # RAG: rewrite → retrieve → generate
├── evaluation/
│   ├── tests.jsonl           # 15 test questions + reference answers
│   ├── test.py               # Test loader
│   └── eval.py                # MRR, nDCG, LLM-as-judge
├── requirements.txt
└── README.md
```

## Architecture

```
Documents → Chunks → BGE Embeddings → ChromaDB
                                           ↓
User Question → Gemini Rewrite → Retriever.invoke() → Top-k Chunks
                                                           ↓
                                            Gemini + Context → Answer
                                                           ↓
                                              Gemini Judge → Scores
```

## Evaluation Metrics

**Retrieval Quality**
- **MRR** (Mean Reciprocal Rank): position of the first relevant result
- **nDCG** (Normalized Discounted Cumulative Gain): ranking quality across all results
- **Keyword Coverage**: percentage of expected keywords found in retrieved chunks

**Answer Quality (LLM-as-Judge)**
- **Accuracy** (1–5): factual correctness vs. reference answer
- **Completeness** (1–5): coverage of all aspects of the question
- **Relevance** (1–5): directness of the answer to the question

## Status

Core pipeline implemented end-to-end: ingestion, retrieval, generation, and evaluation (retrieval metrics + LLM-as-judge) are all functional and wired together.