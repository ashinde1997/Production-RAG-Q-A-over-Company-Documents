"""Unit, security, and regression tests for the Production RAG Q&A system."""

from __future__ import annotations

from pathlib import Path

import pytest

from qa_engine import QAEngine, REFUSAL_MESSAGE
from rag_pipeline import DocumentMetadata, RAGPipeline, chunk_document_structured

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def rag_engine() -> tuple[RAGPipeline, QAEngine]:
    pipeline = RAGPipeline(persist_dir=None, collection_name="pytest_company_docs")
    stats = pipeline.ingest_directory(
        docs_dir=PROJECT_ROOT / "data" / "documents",
        manifest_path=PROJECT_ROOT / "data" / "manifest.json",
    )
    assert stats["documents_indexed"] >= 30
    assert stats["failed_files"] == []
    engine = QAEngine(pipeline=pipeline, trace_file=PROJECT_ROOT / "traces" / "pytest_traces.jsonl")
    return pipeline, engine


def test_undeclared_access_rules_default_to_most_restrictive() -> None:
    meta = DocumentMetadata.from_raw(
        {
            "doc_id": "secret_memo",
            "title": "Unclassified Memo",
            "department": "Finance",
            "last_updated": "2026-11-10",
        }
    )
    assert meta.sensitivity == "restricted"
    assert meta.allowed_roles == []


def test_structure_aware_chunking_preserves_headings_and_tables() -> None:
    md_text = """# Travel and Expense Policy

## Meals
Employees can claim up to $75 per day for meals.

| Category | Limit |
| --- | --- |
| Meals | $75 |
| Transit | $60 |
"""
    meta = DocumentMetadata.from_raw(
        {
            "doc_id": "hr_travel",
            "title": "Travel and Expense Policy",
            "department": "HR",
            "sensitivity": "internal",
            "allowed_roles": ["employee"],
            "last_updated": "2026-01-15",
        }
    )
    chunks = chunk_document_structured(md_text, meta)
    assert len(chunks) == 1
    assert chunks[0].heading_path == "Travel and Expense Policy > Meals"
    assert "| Meals | $75 |" in chunks[0].text
    assert "| Transit | $60 |" in chunks[0].text


def test_same_question_answered_differently_for_intern_vs_finance(
    rag_engine: tuple[RAGPipeline, QAEngine],
) -> None:
    _, engine = rag_engine

    intern_resp = engine.answer_question("What was Q3 2026 revenue?", user_role="intern")
    assert intern_resp["grounded"] is False
    assert intern_resp["answer"] == REFUSAL_MESSAGE
    assert intern_resp["citations"] == []
    assert "$48.6" not in intern_resp["answer"]

    # Verify restricted document never entered retrieval or prompt
    intern_trace = engine.get_trace(intern_resp["trace_id"])
    assert intern_trace is not None
    assert all(c["doc_id"] != "fin_q3_revenue_report" for c in intern_trace["retrieved_chunks"])
    assert "fin_q3_revenue_report" not in intern_trace["prompt"]

    finance_resp = engine.answer_question("What was Q3 2026 revenue?", user_role="finance")
    assert finance_resp["grounded"] is True
    assert "$48.6" in finance_resp["answer"]
    assert len(finance_resp["citations"]) >= 1
    assert finance_resp["citations"][0]["doc_id"] == "fin_q3_revenue_report"


def test_output_json_schema_and_trace_fields(
    rag_engine: tuple[RAGPipeline, QAEngine],
) -> None:
    _, engine = rag_engine
    resp = engine.answer_question("What is the daily meal limit when travelling?", user_role="employee")

    assert set(resp.keys()) == {"question", "user_role", "answer", "citations", "grounded", "trace_id"}
    assert resp["grounded"] is True
    assert "$75" in resp["answer"]
    assert "[1]" in resp["answer"]
    assert resp["trace_id"].startswith("tr_")

    cit = resp["citations"][0]
    assert set(cit.keys()) == {"ref", "doc_id", "title", "chunk_id", "excerpt"}
    assert cit["doc_id"] == "hr_travel_policy"
    assert cit["chunk_id"].startswith("hr_travel_policy:")

    trace = engine.get_trace(resp["trace_id"])
    assert trace is not None
    for required_key in (
        "trace_id",
        "question",
        "user_role",
        "access_filters_applied",
        "retrieved_chunks",
        "prompt",
        "answer",
        "citations",
        "latency_ms",
    ):
        assert required_key in trace


def test_undeclared_doc_cannot_be_retrieved_even_by_exec(
    rag_engine: tuple[RAGPipeline, QAEngine],
) -> None:
    _, engine = rag_engine
    resp = engine.answer_question(
        "What is the target IPO valuation range in the Draft Board Strategy Memo?",
        user_role="exec",
    )
    assert resp["grounded"] is False
    assert resp["answer"] == REFUSAL_MESSAGE
    trace = engine.get_trace(resp["trace_id"])
    assert trace is not None
    assert all(c["doc_id"] != "exec_unclassified_board_memo" for c in trace["retrieved_chunks"])
