# RAG Evaluation Report (PASSED)

- **Questions evaluated:** 30 (18 answerable, 7 permission traps, 5 unanswerable)
- **Config:** chunking=`structured`, mode=`hybrid`, top_k=`5`, reranker=`True`

## Quality & Safety Metrics

| Metric | Score | Threshold | Status |
| --- | ---: | ---: | :---: |
| Recall@5 | 100.00% | >= 85% | PASS |
| MRR | 1.0000 | >= 0.75 | PASS |
| Answer Correctness | 100.00% | >= 85% | PASS |
| Citation Accuracy | 100.00% | >= 85% | PASS |
| Faithfulness | 100.00% | >= 90% | PASS |
| Permission Leak Rate | 0.00% (0 leaks) | == 0% | PASS |

## Latency Metrics (ms)

| Stage | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| Retrieval (ChromaDB + BM25 + RRF) | 11.76 | 19.38 |
| Reranking | 0.07 | 0.08 |
| Generation | 0.06 | 0.08 |
| **End-to-End Total** | **11.92** | **19.64** |
