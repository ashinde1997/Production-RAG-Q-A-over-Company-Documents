"""Production RAG Ingestion and Permission-Aware Hybrid Retrieval Pipeline.

Implements:
1. Multi-format document loading (PDF, DOCX, TXT, MD) via Milestone 1 `fs_tools`.
2. Structure-aware chunking (preserves headings, sections, and tables intact;
   attaches hierarchical `heading_path` to every chunk) + fixed-size chunking
   baseline for ablation experiments.
3. Strict metadata & fail-closed access control: any document with missing or
   empty access rules defaults to `sensitivity="restricted"` and `allowed_roles=[]`
   (never public).
4. Dual indexing: ChromaDB vector database (HuggingFace `all-MiniLM-L6-v2` ONNX
   embeddings by default, or OpenAI `text-embedding-3-small`) + BM25Okapi keyword index.
5. Permission-aware hybrid search: role filters are enforced INSIDE both the
   ChromaDB query (`where` clause) and BM25 scoring before any chunk is returned,
   combined via Reciprocal Rank Fusion (RRF) with an optional lexical-semantic
   reranker.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

from fs_tools import read_file

KNOWN_ROLES: tuple[str, ...] = (
    "intern",
    "employee",
    "engineer",
    "hr",
    "finance",
    "legal",
    "it",
    "exec",
)

VALID_SENSITIVITIES = {"public", "internal", "confidential", "restricted"}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving codes like `ERR-4290` or `SEV-1`."""
    return _TOKEN_RE.findall(text.lower())


@dataclass
class DocumentMetadata:
    """Validated metadata and access control rules for a source document."""

    doc_id: str
    title: str
    department: str
    sensitivity: str
    allowed_roles: list[str]
    last_updated: str

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "DocumentMetadata":
        """Build metadata with fail-closed access control defaults.

        Any document missing `allowed_roles` or `sensitivity` defaults to the
        most restrictive setting (`sensitivity="restricted"`, `allowed_roles=[]`),
        never to public.
        """
        doc_id = str(raw["doc_id"]).strip()
        title = str(raw.get("title") or doc_id).strip()
        department = str(raw.get("department") or "Unknown").strip()
        last_updated = str(raw.get("last_updated") or "1970-01-01").strip()

        raw_sensitivity = raw.get("sensitivity")
        raw_roles = raw.get("allowed_roles")

        if (
            not raw_sensitivity
            or str(raw_sensitivity).strip().lower() not in VALID_SENSITIVITIES
            or raw_roles is None
            or not isinstance(raw_roles, list)
            or len(raw_roles) == 0
        ):
            # Fail-closed: undeclared or invalid access rules -> most restrictive
            sensitivity = "restricted"
            allowed_roles: list[str] = []
        else:
            sensitivity = str(raw_sensitivity).strip().lower()
            allowed_roles = sorted(
                {str(r).strip().lower() for r in raw_roles if str(r).strip()}
            )

        return cls(
            doc_id=doc_id,
            title=title,
            department=department,
            sensitivity=sensitivity,
            allowed_roles=allowed_roles,
            last_updated=last_updated,
        )


@dataclass
class Chunk:
    """A single indexed chunk with full document metadata and heading path."""

    chunk_id: str
    doc_id: str
    title: str
    department: str
    sensitivity: str
    allowed_roles: list[str]
    last_updated: str
    heading_path: str
    text: str

    def to_chroma_metadata(self) -> dict[str, Any]:
        """Serialize metadata for ChromaDB with per-role boolean flags for native `where` filtering."""
        meta: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "department": self.department,
            "sensitivity": self.sensitivity,
            "allowed_roles_csv": ",".join(self.allowed_roles),
            "last_updated": self.last_updated,
            "heading_path": self.heading_path,
        }
        allowed_set = set(self.allowed_roles)
        for role in KNOWN_ROLES:
            meta[f"role_{role}"] = role in allowed_set
        return meta


@dataclass
class RetrievedChunk:
    """A retrieved chunk annotated with semantic, keyword, RRF, and optional rerank scores."""

    chunk: Chunk
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "department": self.chunk.department,
            "sensitivity": self.chunk.sensitivity,
            "heading_path": self.chunk.heading_path,
            "semantic_score": round(self.semantic_score, 4),
            "keyword_score": round(self.keyword_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
        }


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and "|" in stripped[1:-1]


def chunk_document_structured(
    content: str,
    meta: DocumentMetadata,
    max_chars: int = 900,
) -> list[Chunk]:
    """Structure-aware chunker that preserves headings, sections, and tables intact.

    Tracks `#`, `##`, `###` headings (and PDF plain title/section headings), keeps
    Markdown tables atomic, and attaches the full `heading_path` (e.g.,
    `Travel and Expense Policy > Meals`) to every chunk.
    """
    lines = content.splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []

    current_heading_path = meta.title
    current_blocks: list[str] = []

    i = 0
    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()

        if not stripped:
            i += 1
            continue

        # Markdown headings
        md_heading = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if md_heading:
            if current_blocks:
                sections.append((current_heading_path, current_blocks))
                current_blocks = []
            level = len(md_heading.group(1))
            heading_text = md_heading.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            if not heading_stack and level > 1:
                heading_stack.append((1, meta.title))
            heading_stack.append((level, heading_text))
            current_heading_path = " > ".join(h[1] for h in heading_stack)
            i += 1
            continue

        # Keep entire Markdown table as a single atomic block
        if _is_table_line(stripped):
            table_lines: list[str] = []
            while i < len(lines) and _is_table_line(lines[i].strip()):
                table_lines.append(lines[i].strip())
                i += 1
            current_blocks.append("\n".join(table_lines))
            continue

        # Plain-text / PDF short title-case section heading heuristic
        if (
            len(stripped) <= 60
            and not stripped.endswith((".", ":", ";", ","))
            and stripped[0].isupper()
            and i + 1 < len(lines)
            and len(lines[i + 1].strip()) > 40
            and stripped != meta.title
            and len(stripped.split()) <= 6
            and not any(ch.isdigit() for ch in stripped)
        ):
            if current_blocks:
                sections.append((current_heading_path, current_blocks))
                current_blocks = []
            heading_stack = [(1, meta.title), (2, stripped)]
            current_heading_path = f"{meta.title} > {stripped}"
            i += 1
            continue

        # Normal paragraph: accumulate contiguous non-empty, non-heading, non-table lines
        para_lines = [stripped]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not re.match(r"^#{1,3}\s+", lines[i].strip())
            and not _is_table_line(lines[i].strip())
        ):
            # Stop if next line looks like a PDF section header
            nxt = lines[i].strip()
            if (
                len(nxt) <= 50
                and not nxt.endswith((".", ":", ";", ","))
                and nxt[0].isupper()
                and i + 1 < len(lines)
                and len(lines[i + 1].strip()) > 40
                and len(nxt.split()) <= 5
                and not any(ch.isdigit() for ch in nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        current_blocks.append(" ".join(para_lines))

    if current_blocks:
        sections.append((current_heading_path, current_blocks))

    if not sections and content.strip():
        sections.append((meta.title, [content.strip()]))

    chunks: list[Chunk] = []
    chunk_idx = 0

    for heading_path, blocks in sections:
        buffer: list[str] = []
        buffer_len = 0

        for block in blocks:
            # Never split a table block; flush buffer first if adding exceeds max_chars
            if buffer and buffer_len + len(block) + 2 > max_chars:
                chunk_idx += 1
                body = "\n\n".join(buffer)
                chunks.append(
                    Chunk(
                        chunk_id=f"{meta.doc_id}:{chunk_idx}",
                        doc_id=meta.doc_id,
                        title=meta.title,
                        department=meta.department,
                        sensitivity=meta.sensitivity,
                        allowed_roles=list(meta.allowed_roles),
                        last_updated=meta.last_updated,
                        heading_path=heading_path,
                        text=f"[{heading_path}]\n{body}",
                    )
                )
                buffer = [block]
                buffer_len = len(block)
            else:
                buffer.append(block)
                buffer_len += len(block) + 2

        if buffer:
            chunk_idx += 1
            body = "\n\n".join(buffer)
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.doc_id}:{chunk_idx}",
                    doc_id=meta.doc_id,
                    title=meta.title,
                    department=meta.department,
                    sensitivity=meta.sensitivity,
                    allowed_roles=list(meta.allowed_roles),
                    last_updated=meta.last_updated,
                    heading_path=heading_path,
                    text=f"[{heading_path}]\n{body}",
                )
            )

    return chunks


def chunk_document_fixed(
    content: str,
    meta: DocumentMetadata,
    chunk_size: int = 350,
    overlap: int = 50,
) -> list[Chunk]:
    """Fixed-size character window chunker (baseline for notebook comparison)."""
    text = content.strip()
    if not text:
        return []
    chunks: list[Chunk] = []
    start = 0
    idx = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        idx += 1
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.doc_id}:fixed:{idx}",
                    doc_id=meta.doc_id,
                    title=meta.title,
                    department=meta.department,
                    sensitivity=meta.sensitivity,
                    allowed_roles=list(meta.allowed_roles),
                    last_updated=meta.last_updated,
                    heading_path=meta.title,
                    text=piece,
                )
            )
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


def _build_embedding_function(provider: str = "onnx") -> Any:
    """Create a ChromaDB embedding function (HuggingFace ONNX MiniLM or OpenAI)."""
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when embedding_provider='openai'")
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=api_key,
            model_name=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        )
    # Default: HuggingFace sentence-transformers/all-MiniLM-L6-v2 via ONNXRuntime
    return embedding_functions.ONNXMiniLM_L6_V2()


class RAGPipeline:
    """End-to-end ingestion, vector + BM25 indexing, and permission-aware hybrid retrieval."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str = "company_documents",
        embedding_provider: str | None = None,
        chunking_strategy: str = "structured",
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self.collection_name = collection_name
        self.embedding_provider = embedding_provider or os.getenv("EMBEDDING_PROVIDER", "onnx")
        self.chunking_strategy = chunking_strategy

        self._embedding_fn = _build_embedding_function(self.embedding_provider)
        if self.persist_dir is not None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        self.chunks: list[Chunk] = []
        self.chunks_by_id: dict[str, Chunk] = {}
        self.doc_metadata: dict[str, DocumentMetadata] = {}
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus_tokens: list[list[str]] = []

    def ingest_directory(
        self,
        docs_dir: str | Path,
        manifest_path: str | Path,
        reset: bool = True,
    ) -> dict[str, Any]:
        """Load documents using `fs_tools`, chunk them, and build ChromaDB + BM25 indexes."""
        t0 = time.perf_counter()
        docs_dir = Path(docs_dir)
        manifest_data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        entries = manifest_data.get("documents", [])

        if reset:
            try:
                self._client.delete_collection(self.collection_name)
            except Exception:
                pass
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self._embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )

        all_chunks: list[Chunk] = []
        self.doc_metadata.clear()
        failed_files: list[str] = []

        for entry in entries:
            meta = DocumentMetadata.from_raw(entry)
            self.doc_metadata[meta.doc_id] = meta

            filepath = docs_dir / entry["filename"]
            parsed = read_file(str(filepath))
            if not parsed["success"]:
                failed_files.append(f"{entry['filename']}: {parsed['error']}")
                continue

            if self.chunking_strategy == "fixed":
                doc_chunks = chunk_document_fixed(parsed["content"], meta)
            else:
                doc_chunks = chunk_document_structured(parsed["content"], meta)

            all_chunks.extend(doc_chunks)

        self.chunks = all_chunks
        self.chunks_by_id = {c.chunk_id: c for c in all_chunks}

        # Index into ChromaDB in batches
        batch_size = 64
        for start in range(0, len(all_chunks), batch_size):
            batch = all_chunks[start : start + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.to_chroma_metadata() for c in batch],
            )

        # Build BM25 keyword index over the exact same chunks
        self._bm25_corpus_tokens = [
            tokenize(f"{c.title} {c.heading_path} {c.text}") for c in all_chunks
        ]
        self._bm25 = BM25Okapi(self._bm25_corpus_tokens) if self._bm25_corpus_tokens else None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "documents_indexed": len(entries) - len(failed_files),
            "chunks_indexed": len(all_chunks),
            "failed_files": failed_files,
            "chunking_strategy": self.chunking_strategy,
            "ingestion_ms": round(elapsed_ms, 2),
        }

    def _semantic_search(
        self,
        query: str,
        user_role: str,
        candidate_k: int,
    ) -> tuple[list[tuple[str, float]], dict[str, Any]]:
        """Run ChromaDB semantic search with the role filter applied INSIDE the query."""
        role = user_role.strip().lower()
        if role not in KNOWN_ROLES:
            return [], {"chroma_where": "DENY_UNKNOWN_ROLE"}

        where_filter: dict[str, Any] = {f"role_{role}": True}
        # Count authorized chunks so n_results never exceeds available documents
        authorized_count = sum(1 for c in self.chunks if role in c.allowed_roles)
        if authorized_count == 0:
            return [], {"chroma_where": where_filter}

        n_results = min(candidate_k, authorized_count)
        res = self._collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter,
        )
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]

        ranked: list[tuple[str, float]] = []
        for cid, dist in zip(ids, distances):
            # Cosine distance -> similarity in [0, 1]
            sim = max(0.0, 1.0 - float(dist))
            ranked.append((cid, sim))
        return ranked, {"chroma_where": where_filter}

    def _keyword_search(
        self,
        query: str,
        user_role: str,
        candidate_k: int,
    ) -> list[tuple[str, float]]:
        """Run BM25 keyword search with role access enforced BEFORE scoring/ranking."""
        role = user_role.strip().lower()
        if self._bm25 is None or role not in KNOWN_ROLES:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        raw_scores = self._bm25.get_scores(q_tokens)
        authorized_scored: list[tuple[str, float]] = []
        for chunk, score in zip(self.chunks, raw_scores):
            if role not in chunk.allowed_roles:
                continue  # Permission filter enforced inside retrieval
            if score > 0.0:
                authorized_scored.append((chunk.chunk_id, float(score)))

        authorized_scored.sort(key=lambda item: item[1], reverse=True)
        return authorized_scored[:candidate_k]

    @staticmethod
    def _rerank(query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Lightweight lexical-semantic reranker combining RRF, heading match, and query term coverage."""
        q_tokens = [t for t in tokenize(query) if len(t) > 2]
        q_set = set(q_tokens)
        if not q_set:
            for item in candidates:
                item.rerank_score = item.rrf_score
            return candidates

        max_kw = max((c.keyword_score for c in candidates), default=1.0) or 1.0
        for item in candidates:
            chunk_tokens = set(tokenize(item.chunk.text))
            heading_tokens = set(tokenize(item.chunk.heading_path))
            coverage = len(q_set & chunk_tokens) / len(q_set)
            heading_overlap = len(q_set & heading_tokens) / len(q_set)
            norm_kw = item.keyword_score / max_kw
            item.rerank_score = (
                0.45 * item.semantic_score
                + 0.25 * norm_kw
                + 0.20 * coverage
                + 0.10 * heading_overlap
            )

        candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return candidates

    def retrieve(
        self,
        query: str,
        user_role: str,
        top_k: int = 5,
        mode: str = "hybrid",
        rrf_k: int = 60,
        use_reranker: bool = False,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Permission-aware retrieval supporting hybrid (RRF), semantic, and keyword modes.

        Returns:
            A tuple of `(retrieved_chunks, retrieval_metadata)` where `retrieval_metadata`
            records the exact access filters applied and per-stage latency.
        """
        t_start = time.perf_counter()
        role = user_role.strip().lower()
        candidate_k = max(top_k * 3, 15)

        semantic_hits: list[tuple[str, float]] = []
        keyword_hits: list[tuple[str, float]] = []
        filter_info: dict[str, Any] = {
            "user_role": role,
            "mode": mode,
            "bm25_predicate": f"'{role}' in chunk.allowed_roles",
        }

        if mode in {"hybrid", "semantic"}:
            semantic_hits, sem_filter = self._semantic_search(query, role, candidate_k)
            filter_info.update(sem_filter)

        if mode in {"hybrid", "keyword"}:
            keyword_hits = self._keyword_search(query, role, candidate_k)

        sem_scores = {cid: score for cid, score in semantic_hits}
        kw_scores = {cid: score for cid, score in keyword_hits}

        sem_ranks = {cid: rank for rank, (cid, _) in enumerate(semantic_hits, start=1)}
        kw_ranks = {cid: rank for rank, (cid, _) in enumerate(keyword_hits, start=1)}

        candidate_ids = set(sem_ranks.keys()) | set(kw_ranks.keys())
        fused: list[RetrievedChunk] = []

        for cid in candidate_ids:
            chunk = self.chunks_by_id.get(cid)
            if chunk is None or role not in chunk.allowed_roles:
                # Defense-in-depth assertion: unauthorized chunks can never enter results
                continue

            rrf = 0.0
            if cid in sem_ranks:
                rrf += 1.0 / (rrf_k + sem_ranks[cid])
            if cid in kw_ranks:
                rrf += 1.0 / (rrf_k + kw_ranks[cid])

            fused.append(
                RetrievedChunk(
                    chunk=chunk,
                    semantic_score=sem_scores.get(cid, 0.0),
                    keyword_score=kw_scores.get(cid, 0.0),
                    rrf_score=rrf,
                )
            )

        if mode == "semantic":
            fused.sort(key=lambda c: c.semantic_score, reverse=True)
        elif mode == "keyword":
            fused.sort(key=lambda c: c.keyword_score, reverse=True)
        else:
            fused.sort(key=lambda c: (c.rrf_score, c.semantic_score), reverse=True)

        retrieval_ms = (time.perf_counter() - t_start) * 1000.0

        t_rerank = time.perf_counter()
        if use_reranker and fused:
            fused = self._rerank(query, fused[: max(top_k * 2, 10)])
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0 if use_reranker else 0.0

        return fused[:top_k], {
            "access_filters": filter_info,
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
        }


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    pipeline = RAGPipeline(persist_dir=base / "chroma_db")
    stats = pipeline.ingest_directory(
        docs_dir=base / "data" / "documents",
        manifest_path=base / "data" / "manifest.json",
    )
    print("Ingestion complete:", json.dumps(stats, indent=2))
