# Production RAG Q&A over Company Documents

A production-grade, permission-aware Retrieval-Augmented Generation (RAG) system over company documents with hybrid search (ChromaDB vector search + BM25 via Reciprocal Rank Fusion), inline source citations, end-to-end tracing, and an automated CI evaluation gate.

## Architecture & Key Features

- **Multi-Format Document Ingestion (`rag_pipeline.py` + `fs_tools.py`):** Loads PDF, DOCX, TXT, and Markdown files using the Milestone 1 file system tools.
- **Structure-Aware Chunking:** Preserves headings, sections, and Markdown tables intact while attaching hierarchical `heading_path` metadata (e.g., `Travel and Expense Policy > Meals`) to every chunk.
- **Fail-Closed Access Control:** Every chunk stores `doc_id`, `title`, `department`, `sensitivity`, `allowed_roles`, and `last_updated`. Documents with missing or undeclared access rules automatically default to `sensitivity="restricted"` and `allowed_roles=[]` (never public).
- **Permission-Aware Hybrid Search:** Role access filters are enforced **inside** both ChromaDB (`where={"role_<role>": True}`) and BM25 before any text reaches the prompt or model. Semantic (`all-MiniLM-L6-v2` ONNX embeddings) and keyword rankings are fused with Reciprocal Rank Fusion (RRF) and refined with a lightweight reranker.
- **Grounded Citations & Safe Refusal (`qa_engine.py`):** Returns strict JSON with `[1]`-style inline citations (`doc_id`, `title`, `chunk_id`, `excerpt`). Refuses with `"I don't have enough information to answer that."` without revealing that a restricted document exists.
- **End-to-End Tracing:** Every answer returns a unique `trace_id` and persists full traces (question, role, access filters, retrieved chunks + scores, prompt, answer, citations, and per-stage latency) to `traces/traces.jsonl`.
- **Automated CI Eval Gate (`evals/` + `.github/workflows/evals.yml`):** Evaluates 30 questions (18 answerable, 7 permission traps, 5 unanswerable) on every pull request and fails the build if any metric drops below threshold or if a single permission leak is detected.

## Project Structure

```text
Production RAG Q&A over Company Documents/
├── fs_tools.py                   # Milestone 1 document parser (PDF, DOCX, TXT, MD)
├── generate_dataset.py           # Generates 32 company docs across 5 departments + manifest.json
├── rag_pipeline.py               # Structure-aware chunking, ChromaDB + BM25, RRF, reranking
├── qa_engine.py                  # Permission-aware cited Q&A engine + JSONL tracing
├── demo.py                       # End-to-end demo script (intern vs finance, traces, CI gate)
├── experiments.ipynb             # Executed Jupyter notebook with ablation experiments & charts
├── data/
│   ├── documents/                # 32 company documents (HR, Finance, Engineering, Legal, IT)
│   └── manifest.json             # Document metadata & access control rules
├── evals/
│   ├── eval_dataset.json         # 30 evaluation questions (answerable, traps, unanswerable)
│   ├── run_evals.py              # Eval runner & CI quality gate
│   ├── report.json               # Latest machine-readable eval report
│   └── report.md                 # Latest Markdown metrics summary
├── tests/
│   └── test_rag_system.py        # Unit & permission security tests
├── .github/workflows/evals.yml   # GitHub Actions CI workflow
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

(Optional) Copy `.env.example` to `.env` and set `OPENAI_API_KEY` if you want OpenAI chat completions for synthesis; otherwise the engine runs completely locally with HuggingFace `all-MiniLM-L6-v2` ONNX embeddings and deterministic extractive synthesis.

## Usage

### 1. Ingest documents
```bash
python rag_pipeline.py
```

### 2. Ask a question (with role-based access control)
```bash
# Grounded answer for an authorized role
python qa_engine.py --question "What is the daily meal limit when travelling?" --role employee --show-trace

# Same restricted question for intern (refusal) vs finance (cited answer)
python qa_engine.py --question "What was Q3 2026 revenue?" --role intern
python qa_engine.py --question "What was Q3 2026 revenue?" --role finance
```

### 3. Run the evaluation suite & unit tests
```bash
pytest -v
python evals/run_evals.py
```

### 4. Run the full demo script
```bash
python demo.py
```

## Performance Metrics

Evaluated on 30 questions (18 answerable, 7 permission traps, 5 unanswerable) with `structured` chunking, `hybrid` (RRF) retrieval + reranker, `K=5`:

| Metric | Score | CI Threshold | Status |
| --- | ---: | ---: | :---: |
| Recall@5 | 100.00% | >= 85% | PASS |
| MRR | 1.0000 | >= 0.75 | PASS |
| Answer Correctness | 100.00% | >= 85% | PASS |
| Citation Accuracy | 100.00% | >= 85% | PASS |
| Faithfulness | 100.00% | >= 90% | PASS |
| Permission Leak Rate | 0.00% (0 leaks) | == 0% | PASS |

| Latency Stage | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| Retrieval (ChromaDB + BM25 + RRF) | 12.89 | 17.93 |
| Reranking | 0.07 | 0.08 |
| Generation | 0.06 | 0.08 |
| **End-to-End Total** | **13.04** | **18.09** |
