# RAG Arena

> **Three retrieval strategies. One corpus. One model. Who wins?**  
> LLM-Only vs Basic RAG vs GraphRAG on biomedical multi-hop Q&A · PubMedQA · 7,000 papers

---

## Key Results

| Pipeline | Avg Prompt Tokens | Avg Total Tokens | Accuracy | Latency |
|----------|:-----------------:|:----------------:|:--------:|:-------:|
| LLM-Only | 92 | 132 | 55% | 0.60s |
| Basic RAG | 1,658 | 1,717 | 80% | 2.24s |
| **GraphRAG** | **458** | **522** | **75%** | **0.65s** |

**GraphRAG uses 72% fewer prompt tokens than Basic RAG while achieving comparable accuracy and running 3.4× faster.**

The token reduction is *structural* — it comes from replacing full-chunk retrieval with a compact entity graph + evidence summary. It holds regardless of which LLM you use.

---

## What This Project Does

Three inference pipelines run on the same question, same model, same corpus:

```
Pipeline 1 — LLM-Only
  Question ──► LLM ──► Answer
  ~90 tokens · answers from parametric memory only

Pipeline 2 — Basic RAG
  Question ──► BGE Embedder ──► FAISS ──► Top-5 chunks (full text) ──► LLM ──► Answer
  ~1,650 tokens · grounded but expensive

Pipeline 3 — GraphRAG  ◄── this is the interesting one
  Question ──► BGE Embedder ──► FAISS ──► Chunk IDs
                                              │
                               Entity lookup (local cache)
                                              │
                          2-hop CO_OCCURS traversal (TigerGraph)
                                              │
                    Compact prompt: entity list + evidence snippets
                                              │
                                            LLM ──► Answer
  ~450 tokens · relational context, 3.4× faster
```

The key insight: instead of sending 5 full text chunks to the LLM, GraphRAG sends a structured summary of the *entities* those chunks mention and their *relationships* in the knowledge graph. Same information, dramatically fewer tokens.

---

## Architecture

```
┌─────────────────────── Offline Ingestion ────────────────────────────┐
│                                                                        │
│  PubMedQA (7,000 papers)                                              │
│       │                                                                │
│       ▼                                                                │
│  BGE-small-en-v1.5 embedder ──► FAISS index (7,474 chunks)           │
│       │                                                                │
│       ▼                                                                │
│  Groq entity extraction ──► TigerGraph Savanna                        │
│                                                                        │
│  Schema:  Document ──CONTAINS──► Chunk ──MENTIONS──► Entity           │
│                                              Entity ◄──CO_OCCURS──► Entity  │
│                                                                        │
│  Stats:   3,783 unique entities · 10,347 CO_OCCURS edges              │
└────────────────────────────────────────────────────────────────────────┘

┌─────────────────────── Query Time ───────────────────────────────────┐
│                                                                        │
│  User question                                                         │
│       │                                                                │
│       ├──► BGE embed ──► FAISS search ──► top-5 chunk IDs             │
│       │                                        │                       │
│       │                         chunk_entities.json lookup            │
│       │                                        │                       │
│       │                     entity_cooccurs.json 2-hop traversal      │
│       │                                        │                       │
│       └──────────────── compact prompt ◄───────┘                      │
│                               │                                        │
│                    LLM (Groq llama-3.3-70b)                           │
│                               │                                        │
│                            Answer                                      │
└────────────────────────────────────────────────────────────────────────┘
```

---

## Why GraphRAG Wins on Tokens

Basic RAG sends this to the LLM:

```
[Full text of chunk 1 — ~300 words]
---
[Full text of chunk 2 — ~300 words]
---
[Full text of chunk 3 — ~300 words]
... × 5
```

GraphRAG sends this:

```
Key entities identified in relevant literature:
  • Mitochondria [CELL_COMPONENT]
  • Programmed Cell Death [PROCESS]
  • Cytochrome C [PROTEIN]

Related concepts (graph-expanded):
  • Reactive Oxygen Species [CHEMICAL]
  • Caspase [PROTEIN]

Supporting evidence:
  1. Mitochondrial dynamics were delineated into four categories based on
     distribution, motility, and membrane potential...
  2. CsA treatment resulted in leaves with significantly lower perforations...
```

Same question answered. 72% fewer tokens. The LLM has exactly what it needs.

---

## Evaluation

**Judge:** Rule-based PubMedQA evaluation — extracts yes/no/maybe from the first word of each answer, compares to the gold `final_decision` label. This is the standard PubMedQA protocol.

**BERTScore:** Measures semantic similarity between generated answers and reference long-answers using RoBERTa-large with baseline rescaling.

**Token counting:** Reported directly from provider API usage — both prompt and completion tokens tracked per query.

All three pipelines run on identical questions in identical order. No cherry-picking.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Knowledge Graph | TigerGraph Savanna (cloud) |
| Vector Index | FAISS (cosine similarity) |
| Embeddings | `BAAI/bge-small-en-v1.5` (local, CPU) |
| LLM | Groq `llama-3.3-70b-versatile` |
| Entity Extraction | Groq `llama-3.1-8b-instant` |
| Evaluation | BERTScore (RoBERTa-large) + rule-based PubMedQA judge |
| Dashboard | Streamlit + Plotly |
| LLM Client | OpenAI-compatible provider rotation (Groq → OpenRouter → fallback) |
| Dataset | PubMedQA (7,000 labeled biomedical Q&A pairs) |

**No LangChain. No LlamaIndex.** Every pipeline is built from scratch so every design decision is explicit and auditable.

---

## Quickstart

### Prerequisites
- Python 3.10+
- TigerGraph Savanna account (free tier works)
- Groq API key (free)
- OpenRouter API key (free, for fallback)

### Setup

```bash
git clone https://github.com/YOUR_USERNAME/rag-arena.git
cd rag-arena

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
cp .env.template .env        # fill in your API keys
```

### Run the dashboard

```bash
streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501)

### Run the benchmark

```bash
# Quick smoke test (5 questions, ~2 min)
python scripts/run_benchmark.py --n 5 --skip-bertscore

# Standard run (20 questions, ~5 min)
python scripts/run_benchmark.py --n 20

# Full benchmark (500 questions, run overnight)
python scripts/run_benchmark.py --n 500 --final
```

Results are saved to `results/benchmark_<timestamp>.csv`. The dashboard auto-loads the latest CSV.

---

## Project Structure

```
rag-arena/
│
├── pipelines/
│   ├── common.py              # LLM client with provider rotation
│   ├── pipeline1_llm_only.py  # Baseline: no retrieval
│   ├── pipeline2_basic_rag.py # FAISS vector search → full chunks
│   └── pipeline3_graphrag.py  # FAISS → entity graph → compact prompt
│
├── evaluation/
│   ├── llm_judge.py           # Rule-based PubMedQA judge + LLM fallback
│   ├── bertscore_eval.py      # BERTScore with baseline rescaling
│   └── token_counter.py       # Token counting, cost tracking, summaries
│
├── scripts/
│   ├── run_benchmark.py       # Main benchmark runner (CLI)
│   ├── extract_entities_cache.py  # Entity extraction from corpus
│   ├── ingest_tg_graphrag.py  # Bulk upsert to TigerGraph
│   ├── setup_tg_schema.py     # Create TigerGraph graph schema
│   └── tg_connect.py          # TigerGraph Savanna auth helper
│
├── dashboard/
│   └── app.py                 # 3-tab Streamlit dashboard
│
├── data/                      # Generated files (gitignored)
│   ├── faiss_index.faiss      # Vector index
│   ├── entity_cache.jsonl     # Extracted entities per doc
│   ├── chunk_entities.json    # Chunk → entity mapping
│   ├── entity_attrs.json      # Entity metadata
│   └── entity_cooccurs.json   # Entity co-occurrence graph
│
└── results/                   # Benchmark CSVs (gitignored)
```

---

## Reproducing the Benchmark from Scratch

```bash
# 1. Download and prepare PubMedQA
python scripts/download_data.py

# 2. Build the FAISS index
python scripts/build_faiss_index.py

# 3. Set up TigerGraph schema
python scripts/setup_tg_schema.py

# 4. Extract entities (uses Groq — watch token limits)
python scripts/extract_entities_cache.py

# 5. Ingest everything into TigerGraph
python scripts/ingest_tg_graphrag.py

# 6. Run the benchmark
python scripts/run_benchmark.py --n 20
```

---

## Design Decisions Worth Noting

**Why no LangChain?**  
Every abstraction hides a trade-off. Building pipelines from scratch made the token counting exact, the retrieval logic auditable, and the prompt engineering intentional. The whole system is ~800 lines of Python.

**Why local JSON caches instead of live TigerGraph queries?**  
At benchmark time, network latency would dominate the latency measurement and obscure the actual pipeline differences. The local caches (built once from TigerGraph) make benchmarking fast and reproducible. The live TigerGraph path is used in the dashboard demo.

**Why rule-based judge for PubMedQA?**  
PubMedQA questions have gold `final_decision` labels (yes/no/maybe). Extracting the model's verdict from the first word of its answer and comparing to the gold label is the standard evaluation protocol for this dataset — faster, cheaper, and more reproducible than an LLM judge, which introduces its own model-dependent biases.

**Why report prompt tokens separately from total tokens?**  
Completion token count depends on model verbosity (a stronger model writes longer answers). Prompt token count depends only on retrieval strategy — it's what GraphRAG actually controls. Both are reported; prompt reduction is the primary metric.

---

## Limitations

- Entity extraction covered ~14% of chunks (Groq TPD limit hit during ingestion). Full coverage would likely improve GraphRAG accuracy further.
- BERTScore F1 values are low in absolute terms — this is expected when comparing short factual answers against long reference paragraphs with baseline rescaling.
- Benchmark is 20 questions (PubMedQA validation split). Larger evaluation would give tighter confidence intervals.

---

## License

MIT — see [LICENSE](LICENSE)

---

*Built for the TigerGraph GraphRAG Inference Hackathon · [rag-arena](https://github.com/YOUR_USERNAME/rag-arena)*
