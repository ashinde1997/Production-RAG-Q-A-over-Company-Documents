"""Core File System Tools (reused from Milestone 1) for document loading."""

from __future__ import annotations

import datetime as dt
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".log", ".yaml", ".yml"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf", ".docx"}


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def _extract_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages_text if p), {"page_count": len(reader.pages)}


def _extract_docx(path: Path) -> tuple[str, dict[str, Any]]:
    from docx import Document

    doc = Document(str(path))
    blocks: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading 1"):
            blocks.append(f"# {text}")
        elif style_name.startswith("heading 2"):
            blocks.append(f"## {text}")
        elif style_name.startswith("heading 3"):
            blocks.append(f"### {text}")
        else:
            blocks.append(text)

    for table in doc.tables:
        rows_text: list[str] = []
        for r_idx, row in enumerate(table.rows):
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows_text.append("| " + " | ".join(cells) + " |")
                if r_idx == 0:
                    rows_text.append("| " + " | ".join("---" for _ in cells) + " |")
        if rows_text:
            blocks.append("\n".join(rows_text))

    return "\n\n".join(blocks), {
        "paragraph_count": len(doc.paragraphs),
        "table_count": len(doc.tables),
    }


def _extract_text(path: Path) -> tuple[str, dict[str, Any]]:
    try:
        return path.read_text(encoding="utf-8"), {"encoding": "utf-8"}
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1"), {"encoding": "latin-1"}


def read_file(filepath: str) -> dict[str, Any]:
    """Read a PDF, DOCX, TXT, or MD file and return structured content + metadata."""
    path = Path(filepath).expanduser()
    if not path.exists() or not path.is_file():
        return {
            "success": False,
            "filepath": str(path),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "content": "",
            "metadata": {},
            "error": f"File not found: {filepath}",
        }

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {
            "success": False,
            "filepath": str(path.resolve()),
            "filename": path.name,
            "extension": ext,
            "content": "",
            "metadata": {},
            "error": f"Unsupported file extension '{ext}'.",
        }

    try:
        if ext == ".pdf":
            content, extra_meta = _extract_pdf(path)
        elif ext == ".docx":
            content, extra_meta = _extract_docx(path)
        else:
            content, extra_meta = _extract_text(path)

        stat = path.stat()
        modified_iso = dt.datetime.fromtimestamp(
            stat.st_mtime, tz=dt.timezone.utc
        ).isoformat()
        return {
            "success": True,
            "filepath": str(path.resolve()),
            "filename": path.name,
            "extension": ext,
            "content": content,
            "metadata": {
                "size_bytes": stat.st_size,
                "size_human": _format_size(stat.st_size),
                "modified_date": modified_iso,
                "char_count": len(content),
                "word_count": len(content.split()),
                **extra_meta,
            },
            "error": None,
        }
    except Exception as exc:
        logger.exception("Failed to read %s", filepath)
        return {
            "success": False,
            "filepath": str(path),
            "filename": path.name,
            "extension": ext,
            "content": "",
            "metadata": {},
            "error": str(exc),
        }


def list_files(directory: str, extension: str | None = None) -> list[dict[str, Any]]:
    """List files in a directory with optional extension filtering."""
    dir_path = Path(directory).expanduser()
    if not dir_path.exists() or not dir_path.is_dir():
        return []

    norm_ext = None
    if extension:
        norm_ext = extension.strip().lower()
        if not norm_ext.startswith("."):
            norm_ext = f".{norm_ext}"

    results: list[dict[str, Any]] = []
    for entry in sorted(dir_path.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        ext = entry.suffix.lower()
        if norm_ext and ext != norm_ext:
            continue
        stat = entry.stat()
        results.append(
            {
                "name": entry.name,
                "filepath": str(entry.resolve()),
                "extension": ext,
                "size_bytes": stat.st_size,
                "size_human": _format_size(stat.st_size),
                "modified_date": dt.datetime.fromtimestamp(
                    stat.st_mtime, tz=dt.timezone.utc
                ).isoformat(),
            }
        )
    return results


def write_file(filepath: str, content: str) -> dict[str, Any]:
    """Write UTF-8 text to a file, creating parent directories if needed."""
    path = Path(filepath).expanduser()
    created_dirs = False
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        created_dirs = True
    encoded = content.encode("utf-8")
    path.write_bytes(encoded)
    return {
        "success": True,
        "filepath": str(path.resolve()),
        "bytes_written": len(encoded),
        "created_directories": created_dirs,
        "error": None,
    }


def search_in_file(filepath: str, keyword: str, context_lines: int = 1) -> dict[str, Any]:
    """Case-insensitive keyword search inside a document."""
    file_res = read_file(filepath)
    if not file_res["success"]:
        return {
            "success": False,
            "filepath": filepath,
            "keyword": keyword,
            "match_count": 0,
            "matches": [],
            "error": file_res["error"],
        }

    lines = file_res["content"].splitlines()
    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
    matches = []
    for idx, line in enumerate(lines):
        found = list(pattern.finditer(line))
        if found:
            start = max(0, idx - context_lines)
            end = min(len(lines), idx + context_lines + 1)
            matches.append(
                {
                    "line_number": idx + 1,
                    "line": line.strip(),
                    "occurrences_in_line": len(found),
                    "context": "\n".join(lines[start:end]),
                }
            )
    return {
        "success": True,
        "filepath": file_res["filepath"],
        "keyword": keyword,
        "match_count": sum(m["occurrences_in_line"] for m in matches),
        "matches": matches,
        "error": None,
    }
