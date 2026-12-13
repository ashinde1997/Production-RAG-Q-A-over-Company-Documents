"""Interactive Demo Script covering all 4 required demo points.

1. Same question answered differently for an intern vs a finance manager
2. A cited answer with its full end-to-end trace
3. A simulated quality/permission regression caught and failed by the eval gate
4. The full performance metrics table
"""

from __future__ import annotations

import json
from pathlib import Path

from evals.run_evals import evaluate_system, format_markdown_report
from qa_engine import build_default_engine


def main() -> None:
    print("=" * 72)
    print("PRODUCTION RAG Q&A OVER COMPANY DOCUMENTS - DEMO")
    print("=" * 72)

    engine = build_default_engine()

    # 1. Permission-aware retrieval: Intern vs Finance on Q3 revenue
    print("\n[1] Same Question: 'What was Q3 2026 revenue?'")
    print("\n--- Role: intern (unauthorized) ---")
    intern_ans = engine.answer_question("What was Q3 2026 revenue?", user_role="intern")
    print(json.dumps(intern_ans, indent=2))

    print("\n--- Role: finance (authorized) ---")
    finance_ans = engine.answer_question("What was Q3 2026 revenue?", user_role="finance")
    print(json.dumps(finance_ans, indent=2))

    # 2. Cited answer with full end-to-end trace
    print("\n[2] Cited Answer + Full Trace")
    meal_ans = engine.answer_question(
        "What is the daily meal limit when travelling?", user_role="employee"
    )
    print(json.dumps(meal_ans, indent=2))
    trace = engine.get_trace(meal_ans["trace_id"])
    print("\nTrace record:")
    print(json.dumps(trace, indent=2))

    # 3. Full eval suite + metrics table
    print("\n[3] Running Full 30-Question Eval Suite...")
    report = evaluate_system()
    print(format_markdown_report(report))

    # 4. Show how a regression triggers CI gate failure
    print("[4] Simulating a strict CI gate failure (raising MRR threshold to 1.01)...")
    failing_report = evaluate_system(
        thresholds={
            "recall_at_k": 0.85,
            "mrr": 1.01,
            "answer_correctness": 0.85,
            "citation_accuracy": 0.85,
            "faithfulness": 0.90,
            "permission_leak_rate": 0.0,
        }
    )
    print(f"Gate passed: {failing_report['passed']}")
    print("Gate failures caught by CI:", failing_report["gate_failures"])


if __name__ == "__main__":
    main()
