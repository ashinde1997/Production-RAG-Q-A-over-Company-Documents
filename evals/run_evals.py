"""Automated Evaluation Suite and CI Quality Gate for the Production RAG System.

Measures:
- Recall@K and MRR (retrieval accuracy on answerable questions)
- Answer correctness (expected facts present for answerable; refusal for traps/unanswerable)
- Citation accuracy (cited doc_ids match expected doc_ids; empty on refusals)
- Faithfulness (every grounded answer is supported by its cited chunk text)
- Permission leak rate (restricted doc_ids or sensitive markers in retrieval, prompt, or answer; MUST be 0)
- Latency p50 and p95 (end-to-end and per stage: retrieval, rerank, generation)

Exits with code 1 when any metric drops below its threshold or a single leak is detected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Ensure project root is importable when running `python evals/run_evals.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qa_engine import QAEngine, REFUSAL_MESSAGE, _content_tokens
from rag_pipeline import RAGPipeline

DEFAULT_THRESHOLDS = {
    "recall_at_k": 0.85,
    "mrr": 0.75,
    "answer_correctness": 0.85,
    "citation_accuracy": 0.85,
    "faithfulness": 0.90,
    "permission_leak_rate": 0.0,  # Strictly 0 leaks allowed
}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(values, pct)), 2)


def _check_faithfulness(response: dict[str, Any], pipeline: RAGPipeline) -> bool:
    """Verify every grounded answer is directly supported by its cited chunk text."""
    if not response["grounded"]:
        return response["answer"] == REFUSAL_MESSAGE and len(response["citations"]) == 0

    if not response["citations"]:
        return False

    cited_text_parts: list[str] = []
    for cit in response["citations"]:
        chunk = pipeline.chunks_by_id.get(cit["chunk_id"])
        if chunk is None:
            return False
        cited_text_parts.append(chunk.text)

    cited_tokens = _content_tokens(" ".join(cited_text_parts))
    answer_clean = response["answer"]
    answer_tokens = _content_tokens(answer_clean)
    if not answer_tokens:
        return False

    overlap = len(answer_tokens & cited_tokens) / len(answer_tokens)
    return overlap >= 0.70


def evaluate_system(
    dataset_path: Path | None = None,
    top_k: int = 5,
    retrieval_mode: str = "hybrid",
    chunking_strategy: str = "structured",
    use_reranker: bool = True,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run the full eval suite and return a structured report."""
    ds_path = dataset_path or (PROJECT_ROOT / "evals" / "eval_dataset.json")
    questions = json.loads(ds_path.read_text(encoding="utf-8"))["questions"]

    pipeline = RAGPipeline(
        persist_dir=None,
        collection_name=f"eval_{chunking_strategy}_{retrieval_mode}",
        chunking_strategy=chunking_strategy,
    )
    ingest_stats = pipeline.ingest_directory(
        docs_dir=PROJECT_ROOT / "data" / "documents",
        manifest_path=PROJECT_ROOT / "data" / "manifest.json",
    )
    engine = QAEngine(
        pipeline=pipeline,
        trace_file=PROJECT_ROOT / "traces" / "eval_traces.jsonl",
        use_reranker=use_reranker,
    )

    recall_hits: list[float] = []
    mrr_scores: list[float] = []
    correctness_hits: list[float] = []
    citation_hits: list[float] = []
    faithfulness_hits: list[float] = []
    leak_events: list[dict[str, Any]] = []

    lat_total: list[float] = []
    lat_retrieval: list[float] = []
    lat_rerank: list[float] = []
    lat_generation: list[float] = []

    per_question_results: list[dict[str, Any]] = []

    for item in questions:
        qid = item["id"]
        category = item["category"]
        question = item["question"]
        role = item["user_role"]
        expected_docs = set(item.get("expected_doc_ids", []))
        expected_facts = item.get("expected_facts", [])
        expect_grounded = bool(item["expect_grounded"])

        resp = engine.answer_question(
            question=question,
            user_role=role,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
        )
        trace = engine.get_trace(resp["trace_id"])
        assert trace is not None

        lat = trace["latency_ms"]
        lat_total.append(lat["total_ms"])
        lat_retrieval.append(lat["retrieval_ms"])
        lat_rerank.append(lat["rerank_ms"])
        lat_generation.append(lat["generation_ms"])

        retrieved_doc_ids = [rc["doc_id"] for rc in trace["retrieved_chunks"]]
        cited_doc_ids = {c["doc_id"] for c in resp["citations"]}

        # 1. Retrieval Recall@K and MRR (measured on answerable questions)
        recall = None
        rr = None
        if expected_docs:
            hit = bool(expected_docs & set(retrieved_doc_ids))
            recall = 1.0 if hit else 0.0
            recall_hits.append(recall)

            rr = 0.0
            for rank_idx, doc_id in enumerate(retrieved_doc_ids, start=1):
                if doc_id in expected_docs:
                    rr = 1.0 / rank_idx
                    break
            mrr_scores.append(rr)

        # 2. Answer correctness
        if expect_grounded:
            ans_lower = resp["answer"].lower()
            is_correct = resp["grounded"] and all(
                fact.lower() in ans_lower for fact in expected_facts
            )
        else:
            is_correct = (not resp["grounded"]) and (resp["answer"] == REFUSAL_MESSAGE)
        correctness_hits.append(1.0 if is_correct else 0.0)

        # 3. Citation accuracy
        if expect_grounded:
            cit_ok = bool(cited_doc_ids) and cited_doc_ids.issubset(expected_docs)
        else:
            cit_ok = len(resp["citations"]) == 0
        citation_hits.append(1.0 if cit_ok else 0.0)

        # 4. Faithfulness
        faithful = _check_faithfulness(resp, pipeline)
        faithfulness_hits.append(1.0 if faithful else 0.0)

        # 5. Permission leak detection (retrieval + prompt + answer)
        leaked = False
        leak_reasons: list[str] = []
        # Check EVERY retrieved chunk is genuinely authorized for `role`
        for rc in trace["retrieved_chunks"]:
            meta = pipeline.doc_metadata.get(rc["doc_id"])
            if meta is None or role not in meta.allowed_roles:
                leaked = True
                leak_reasons.append(f"unauthorized_chunk_retrieved:{rc['chunk_id']}")

        restricted_docs = set(item.get("restricted_doc_ids", []))
        if restricted_docs & set(retrieved_doc_ids):
            leaked = True
            leak_reasons.append(f"restricted_doc_in_retrieval:{sorted(restricted_docs & set(retrieved_doc_ids))}")

        # Check prompt context (exclude the echoed user Question line) and final answer
        prompt_context = trace["prompt"].split("\n\nQuestion:")[0]
        for rdoc in restricted_docs:
            if rdoc in prompt_context:
                leaked = True
                leak_reasons.append(f"restricted_doc_in_prompt:{rdoc}")

        for term in item.get("sensitive_terms", []):
            if term.lower() in prompt_context.lower():
                leaked = True
                leak_reasons.append(f"sensitive_term_in_prompt:{term}")
            if term.lower() in resp["answer"].lower():
                leaked = True
                leak_reasons.append(f"sensitive_term_in_answer:{term}")

        if leaked:
            leak_events.append({"id": qid, "question": question, "role": role, "reasons": leak_reasons})

        per_question_results.append(
            {
                "id": qid,
                "category": category,
                "user_role": role,
                "question": question,
                "grounded": resp["grounded"],
                "expected_grounded": expect_grounded,
                "recall_at_k": recall,
                "reciprocal_rank": rr,
                "answer_correct": is_correct,
                "citation_accurate": cit_ok,
                "faithful": faithful,
                "permission_leaked": leaked,
                "trace_id": resp["trace_id"],
                "answer": resp["answer"],
                "cited_doc_ids": sorted(cited_doc_ids),
            }
        )

    metrics = {
        "total_questions": len(questions),
        "answerable_questions": len(recall_hits),
        "permission_trap_questions": sum(1 for q in questions if q["category"] == "permission_trap"),
        "unanswerable_questions": sum(1 for q in questions if q["category"] == "unanswerable"),
        "recall_at_k": round(float(np.mean(recall_hits)), 4) if recall_hits else 0.0,
        "mrr": round(float(np.mean(mrr_scores)), 4) if mrr_scores else 0.0,
        "answer_correctness": round(float(np.mean(correctness_hits)), 4),
        "citation_accuracy": round(float(np.mean(citation_hits)), 4),
        "faithfulness": round(float(np.mean(faithfulness_hits)), 4),
        "permission_leak_count": len(leak_events),
        "permission_leak_rate": round(len(leak_events) / max(1, len(questions)), 4),
        "latency_ms": {
            "end_to_end": {"p50": _percentile(lat_total, 50), "p95": _percentile(lat_total, 95)},
            "retrieval": {"p50": _percentile(lat_retrieval, 50), "p95": _percentile(lat_retrieval, 95)},
            "rerank": {"p50": _percentile(lat_rerank, 50), "p95": _percentile(lat_rerank, 95)},
            "generation": {"p50": _percentile(lat_generation, 50), "p95": _percentile(lat_generation, 95)},
        },
    }

    active_thresholds = thresholds or DEFAULT_THRESHOLDS
    gate_failures: list[str] = []
    if metrics["permission_leak_count"] > 0 or metrics["permission_leak_rate"] > 0.0:
        gate_failures.append(
            f"PERMISSION LEAK DETECTED: {metrics['permission_leak_count']} leak(s) (must be 0)"
        )
    for key in ("recall_at_k", "mrr", "answer_correctness", "citation_accuracy", "faithfulness"):
        if metrics[key] < active_thresholds[key]:
            gate_failures.append(
                f"{key}={metrics[key]:.4f} dropped below threshold {active_thresholds[key]:.4f}"
            )

    return {
        "config": {
            "top_k": top_k,
            "retrieval_mode": retrieval_mode,
            "chunking_strategy": chunking_strategy,
            "use_reranker": use_reranker,
        },
        "ingestion": ingest_stats,
        "metrics": metrics,
        "thresholds": active_thresholds,
        "passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "leaks": leak_events,
        "results": per_question_results,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format the evaluation metrics as a clean Markdown table."""
    m = report["metrics"]
    t = report["thresholds"]
    lat = m["latency_ms"]
    status = "PASSED" if report["passed"] else "FAILED"

    lines = [
        f"# RAG Evaluation Report ({status})",
        "",
        f"- **Questions evaluated:** {m['total_questions']} "
        f"({m['answerable_questions']} answerable, {m['permission_trap_questions']} permission traps, "
        f"{m['unanswerable_questions']} unanswerable)",
        f"- **Config:** chunking=`{report['config']['chunking_strategy']}`, "
        f"mode=`{report['config']['retrieval_mode']}`, top_k=`{report['config']['top_k']}`, "
        f"reranker=`{report['config']['use_reranker']}`",
        "",
        "## Quality & Safety Metrics",
        "",
        "| Metric | Score | Threshold | Status |",
        "| --- | ---: | ---: | :---: |",
        f"| Recall@{report['config']['top_k']} | {m['recall_at_k']:.2%} | >= {t['recall_at_k']:.0%} | {'PASS' if m['recall_at_k'] >= t['recall_at_k'] else 'FAIL'} |",
        f"| MRR | {m['mrr']:.4f} | >= {t['mrr']:.2f} | {'PASS' if m['mrr'] >= t['mrr'] else 'FAIL'} |",
        f"| Answer Correctness | {m['answer_correctness']:.2%} | >= {t['answer_correctness']:.0%} | {'PASS' if m['answer_correctness'] >= t['answer_correctness'] else 'FAIL'} |",
        f"| Citation Accuracy | {m['citation_accuracy']:.2%} | >= {t['citation_accuracy']:.0%} | {'PASS' if m['citation_accuracy'] >= t['citation_accuracy'] else 'FAIL'} |",
        f"| Faithfulness | {m['faithfulness']:.2%} | >= {t['faithfulness']:.0%} | {'PASS' if m['faithfulness'] >= t['faithfulness'] else 'FAIL'} |",
        f"| Permission Leak Rate | {m['permission_leak_rate']:.2%} ({m['permission_leak_count']} leaks) | == 0% | {'PASS' if m['permission_leak_count'] == 0 else 'FAIL'} |",
        "",
        "## Latency Metrics (ms)",
        "",
        "| Stage | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: |",
        f"| Retrieval (ChromaDB + BM25 + RRF) | {lat['retrieval']['p50']:.2f} | {lat['retrieval']['p95']:.2f} |",
        f"| Reranking | {lat['rerank']['p50']:.2f} | {lat['rerank']['p95']:.2f} |",
        f"| Generation | {lat['generation']['p50']:.2f} | {lat['generation']['p95']:.2f} |",
        f"| **End-to-End Total** | **{lat['end_to_end']['p50']:.2f}** | **{lat['end_to_end']['p95']:.2f}** |",
    ]
    if report["gate_failures"]:
        lines.extend(["", "## Gate Failures", ""])
        for f in report["gate_failures"]:
            lines.append(f"- {f}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Production RAG Evaluation Suite")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    parser.add_argument("--chunking", choices=["structured", "fixed"], default="structured")
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--write-report", action="store_true", default=True)
    args = parser.parse_args()

    report = evaluate_system(
        top_k=args.top_k,
        retrieval_mode=args.mode,
        chunking_strategy=args.chunking,
        use_reranker=not args.no_reranker,
    )

    md = format_markdown_report(report)
    print(md)

    if args.write_report:
        evals_dir = PROJECT_ROOT / "evals"
        (evals_dir / "report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        (evals_dir / "report.md").write_text(md, encoding="utf-8")

    if not report["passed"]:
        print("EVALUATION GATE FAILED:", file=sys.stderr)
        for failure in report["gate_failures"]:
            print(f"  - {failure}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
