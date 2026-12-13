"""Permission-Aware Cited Q&A Engine with End-to-End Tracing.

Accepts `(question, user_role)` and returns structured JSON with exact citations
(`doc_id`, `chunk_id`, `title`, `excerpt`), strict refusal when evidence is
insufficient or restricted (without revealing restricted document existence),
and a unique `trace_id` persisted to `traces/traces.jsonl`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from rag_pipeline import RAGPipeline, RetrievedChunk, tokenize

load_dotenv()

REFUSAL_MESSAGE = "I don't have enough information to answer that."

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "have", "how", "i", "if", "in", "is", "it", "may",
    "me", "my", "of", "on", "or", "our", "per", "should", "that", "the",
    "their", "there", "they", "this", "to", "up", "was", "we", "what",
    "when", "where", "which", "who", "will", "with", "would", "you", "your",
    "company", "novacorp", "policy", "standard", "guide", "document",
    "2025", "2026", "2027",
}

SYSTEM_PROMPT = """You are a grounded enterprise Q&A assistant.
Answer the user's question ONLY using the provided context chunks.
Rules:
1. Every factual claim must include an inline citation like [1] or [2] referring to the numbered context chunks.
2. If the provided context does not directly and clearly answer the question, reply with the EXACT string:
   I don't have enough information to answer that.
3. Never guess, extrapolate, or mention documents that are not in the provided context.
4. Keep answers concise, accurate, and directly grounded in the excerpts.
"""


def _content_tokens(text: str) -> set[str]:
    """Return meaningful non-stopword tokens for relevance and grounding checks."""
    return {t for t in tokenize(text) if len(t) > 1 and t not in STOPWORDS}


def _strip_heading_prefix(chunk_text: str) -> str:
    """Remove leading `[Heading > Path]` prefix from a chunk's text body."""
    lines = chunk_text.splitlines()
    if lines and lines[0].startswith("[") and lines[0].endswith("]"):
        return "\n".join(lines[1:]).strip()
    return chunk_text.strip()


def _format_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Build the exact grounded prompt sent to the LLM / synthesizer."""
    if not retrieved:
        return f"Question: {question}\n\nContext: (no authorized documents retrieved)"

    context_blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        context_blocks.append(
            f"[{idx}] doc_id={c.doc_id} | chunk_id={c.chunk_id} | title={c.title} | "
            f"section={c.heading_path}\n{_strip_heading_prefix(c.text)}"
        )
    context_str = "\n\n".join(context_blocks)
    return (
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f"Answer (cite sources as [1], [2], etc., or reply '{REFUSAL_MESSAGE}' if unsupported):"
    )


def _split_candidate_units(text: str) -> list[str]:
    """Split chunk body into sentences and Markdown table data rows (excluding headers)."""
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    units: list[str] = []
    for idx, line in enumerate(raw_lines):
        if line.startswith("|") and line.endswith("|"):
            # Skip separator row like | --- | --- |
            if re.match(r"^\|\s*[-:| ]+\|$", line):
                continue
            # Skip table header row (immediately followed by separator row)
            if idx + 1 < len(raw_lines) and re.match(r"^\|\s*[-:| ]+\|$", raw_lines[idx + 1]):
                continue
            units.append(line)
        else:
            for sent in re.split(r"(?<=[.!?])\s+", line):
                s = sent.strip()
                if s:
                    units.append(s)
    return units


class QAEngine:
    """Permission-aware cited Q&A engine with tracing and LLM/extractive synthesis."""

    def __init__(
        self,
        pipeline: RAGPipeline,
        trace_file: str | Path | None = None,
        use_llm: bool | None = None,
        model: str | None = None,
        min_semantic_score: float = 0.42,
        min_token_overlap: float = 0.45,
        use_reranker: bool = True,
    ) -> None:
        self.pipeline = pipeline
        self.trace_file = (
            Path(trace_file)
            if trace_file is not None
            else Path(__file__).resolve().parent / "traces" / "traces.jsonl"
        )
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)

        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.use_llm = (bool(self.api_key) if use_llm is None else use_llm) and bool(self.api_key)
        self.min_semantic_score = min_semantic_score
        self.min_token_overlap = min_token_overlap
        self.use_reranker = use_reranker

        self._client = None
        if self.use_llm:
            from openai import OpenAI

            kwargs: dict[str, Any] = {"api_key": self.api_key}
            if os.getenv("OPENAI_BASE_URL"):
                kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
            self._client = OpenAI(**kwargs)

        self._traces: dict[str, dict[str, Any]] = {}

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        """Retrieve a recorded trace by its trace_id."""
        if trace_id in self._traces:
            return self._traces[trace_id]
        if self.trace_file.exists():
            for line in self.trace_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("trace_id") == trace_id:
                    return rec
        return None

    def _record_trace(self, trace: dict[str, Any]) -> None:
        self._traces[trace["trace_id"]] = trace
        with self.trace_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace, ensure_ascii=False) + "\n")

    def _has_sufficient_evidence(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
    ) -> bool:
        """Gate whether the retrieved authorized chunks actually support answering."""
        if not retrieved:
            return False

        q_tokens = _content_tokens(question)
        top = retrieved[0]
        top_tokens = _content_tokens(f"{top.chunk.title} {top.chunk.heading_path} {top.chunk.text}")
        overlap = (len(q_tokens & top_tokens) / len(q_tokens)) if q_tokens else 0.0

        # Strong semantic match + meaningful topical overlap, OR strong BM25 exact match
        if top.semantic_score >= self.min_semantic_score and overlap >= self.min_token_overlap:
            return True
        if top.keyword_score >= 5.0 and overlap >= 0.50:
            return True
        return False

    def _synthesize_extractive(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
    ) -> tuple[str, list[dict[str, Any]], bool]:
        """Deterministic grounded extractive answerer with exact citations."""
        q_tokens = _content_tokens(question)
        if not q_tokens:
            return REFUSAL_MESSAGE, [], False

        best_score = -1.0
        best_idx = 0
        best_unit = ""
        best_chunk: RetrievedChunk | None = None

        # Evaluate top-3 retrieved chunks to pick the highest-support factual claim
        for idx, item in enumerate(retrieved[:3], start=1):
            body = _strip_heading_prefix(item.chunk.text)
            units = _split_candidate_units(body)
            heading_tokens = _content_tokens(f"{item.chunk.title} {item.chunk.heading_path}")

            for unit in units:
                u_tokens = _content_tokens(unit)
                if not u_tokens:
                    continue
                direct_overlap = len(q_tokens & u_tokens) / len(q_tokens)
                combined_overlap = len(q_tokens & (u_tokens | heading_tokens)) / len(q_tokens)
                # Prefer units with concrete numbers/values when question asks "how much/what/when"
                has_fact = 0.08 if re.search(r"[\$%\d]|ERR-|SEV-|NDA-|LD-|SEC-|SOC|ISO|PIIA", unit) else 0.0
                rank_bonus = 0.15 if idx == 1 else (0.05 if idx == 2 else 0.0)
                score = (
                    0.45 * direct_overlap
                    + 0.25 * combined_overlap
                    + 0.25 * item.semantic_score
                    + has_fact
                    + rank_bonus
                )
                if score > best_score:
                    best_score = score
                    best_idx = idx
                    best_unit = unit
                    best_chunk = item

        if best_chunk is None or best_score < 0.46:
            return REFUSAL_MESSAGE, [], False

        # Format clean grounded sentence with [1] citation
        excerpt = best_unit.strip()
        if excerpt.startswith("|") and excerpt.endswith("|"):
            # Convert table row into readable sentence
            cells = [c.strip() for c in excerpt.strip("|").split("|")]
            claim = " — ".join(cells)
        else:
            claim = excerpt

        if claim.endswith("."):
            answer = f"{claim[:-1]} [1]."
        else:
            answer = f"{claim} [1]."

        c = best_chunk.chunk
        citations = [
            {
                "ref": 1,
                "doc_id": c.doc_id,
                "title": c.title,
                "chunk_id": c.chunk_id,
                "excerpt": excerpt,
            }
        ]
        return answer, citations, True

    def _synthesize_llm(
        self,
        prompt: str,
        retrieved: list[RetrievedChunk],
    ) -> tuple[str, list[dict[str, Any]], bool]:
        """Generate a cited answer using OpenAI Chat Completions."""
        completion = self._client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        answer = (completion.choices[0].message.content or "").strip()
        if not answer or REFUSAL_MESSAGE.lower() in answer.lower():
            return REFUSAL_MESSAGE, [], False

        cited_nums = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer)})
        citations: list[dict[str, Any]] = []
        for ref_num in cited_nums:
            if 1 <= ref_num <= len(retrieved):
                c = retrieved[ref_num - 1].chunk
                body = _strip_heading_prefix(c.text)
                citations.append(
                    {
                        "ref": ref_num,
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "chunk_id": c.chunk_id,
                        "excerpt": body[:240],
                    }
                )

        if not citations:
            return REFUSAL_MESSAGE, [], False
        return answer, citations, True

    def answer_question(
        self,
        question: str,
        user_role: str,
        top_k: int = 5,
        retrieval_mode: str = "hybrid",
    ) -> dict[str, Any]:
        """Answer a question for a given user_role with strict access control, citations, and tracing."""
        t_total = time.perf_counter()
        trace_id = f"tr_{uuid.uuid4().hex[:6]}"
        role = user_role.strip().lower()

        retrieved, ret_meta = self.pipeline.retrieve(
            query=question,
            user_role=role,
            top_k=top_k,
            mode=retrieval_mode,
            use_reranker=self.use_reranker,
        )

        prompt = _format_prompt(question, retrieved)

        t_gen = time.perf_counter()
        if not self._has_sufficient_evidence(question, retrieved):
            answer, citations, grounded = REFUSAL_MESSAGE, [], False
        elif self._client is not None:
            answer, citations, grounded = self._synthesize_llm(prompt, retrieved)
        else:
            answer, citations, grounded = self._synthesize_extractive(question, retrieved)
        generation_ms = (time.perf_counter() - t_gen) * 1000.0
        total_ms = (time.perf_counter() - t_total) * 1000.0

        response = {
            "question": question,
            "user_role": role,
            "answer": answer,
            "citations": citations,
            "grounded": grounded,
            "trace_id": trace_id,
        }

        trace = {
            "trace_id": trace_id,
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "question": question,
            "user_role": role,
            "access_filters_applied": ret_meta["access_filters"],
            "retrieved_chunks": [r.to_trace_dict() for r in retrieved],
            "prompt": prompt,
            "answer": answer,
            "citations": citations,
            "grounded": grounded,
            "latency_ms": {
                "retrieval_ms": ret_meta["retrieval_ms"],
                "rerank_ms": ret_meta["rerank_ms"],
                "generation_ms": round(generation_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }
        self._record_trace(trace)
        return response


def build_default_engine(persist_dir: Path | None = None) -> QAEngine:
    """Convenience helper that ingests data/documents and returns a ready QAEngine."""
    base = Path(__file__).resolve().parent
    pipeline = RAGPipeline(persist_dir=persist_dir)
    pipeline.ingest_directory(
        docs_dir=base / "data" / "documents",
        manifest_path=base / "data" / "manifest.json",
    )
    return QAEngine(pipeline=pipeline)


def main() -> None:
    parser = argparse.ArgumentParser(description="Production RAG Q&A Engine")
    parser.add_argument("--question", "-q", required=True, help="Question to ask")
    parser.add_argument(
        "--role",
        "-r",
        default="employee",
        help="User role (intern, employee, engineer, hr, finance, legal, it, exec)",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Also print the full end-to-end trace record",
    )
    args = parser.parse_args()

    engine = build_default_engine()
    result = engine.answer_question(args.question, user_role=args.role)
    print(json.dumps(result, indent=2))
    if args.show_trace:
        print("\n--- TRACE ---")
        print(json.dumps(engine.get_trace(result["trace_id"]), indent=2))


if __name__ == "__main__":
    main()
