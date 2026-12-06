"""Markdown heading-aware chunking with an adaptive sliding window.

The chunker works in three steps:

1. ``discover_markdown_files`` finds every ``*.md`` file under the docs folder,
   sorted deterministically by POSIX relative path.
2. ``parse_markdown_sections`` splits a file at ATX headings (``#`` to ``####``)
   while tracking fenced code blocks, so a ``#`` comment inside a code block is
   never mistaken for a heading.  A heading stack produces a breadcrumb such as
   ``"Lab 04: Indexing > B+ Trees"``.
3. Each section is tokenized by whitespace.  Short sections (at most
   ``chunk_size`` words) stay whole; longer ones are covered by a sliding window
   of ``chunk_size`` words that advances by ``chunk_size - overlap`` words.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

DEFAULT_SECTION = "General"
MAX_HEADING_LEVEL = 4  # only #, ##, ### and #### form the hierarchy
CHUNK_INDEX_PAD = 3

_COURSE_REPO = "https://github.com/7ossam-amir/csai302-course"

#: ATX heading: one to six '#', a space, then the title (optional closing '#'s).
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_CLOSING_HASHES_RE = re.compile(r"\s+#+$")
#: Same tokenization as ``str.split()`` (runs of whitespace), but keeps spans.
_TOKEN_RE = re.compile(r"\S+")


class CorpusNotFoundError(FileNotFoundError):
    """Raised when the docs folder is missing or holds no Markdown files."""


@dataclass(frozen=True)
class Section:
    """A heading-delimited block of one Markdown file."""

    breadcrumb: str  # "" when the text precedes the first heading
    text: str


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage plus its provenance."""

    chunk_id: str
    source_path: str  # POSIX path relative to the docs directory
    section: str  # heading breadcrumb, or "General"
    text: str  # raw section slice
    embed_text: str  # what the embedder sees

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ChunkingStats:
    """Summary counters used by the CLI and the report."""

    num_files: int
    num_sections: int
    num_chunks: int
    num_single_chunk_sections: int
    num_windowed_sections: int
    min_words: int
    max_words: int
    mean_words: float


# --------------------------------------------------------------------------- #
# 1. Corpus discovery
# --------------------------------------------------------------------------- #
def discover_markdown_files(docs_dir: str | Path) -> list[Path]:
    """Return every ``*.md`` file under ``docs_dir``, sorted by relative path.

    Hidden folders (``.git``, ``.venv``, ...) are skipped.  A
    ``CorpusNotFoundError`` with setup instructions is raised when the folder
    does not exist or contains no Markdown file.
    """
    root = Path(docs_dir)
    if not root.is_dir():
        raise CorpusNotFoundError(_missing_docs_message(root, exists=False))
    files = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".md"
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    ]
    files.sort(key=lambda path: path.relative_to(root).as_posix())
    if not files:
        raise CorpusNotFoundError(_missing_docs_message(root, exists=True))
    return files


def _missing_docs_message(root: Path, exists: bool) -> str:
    where = f"'{root}'" if exists else f"'{root}' (the folder does not exist)"
    return (
        f"No Markdown documents were found in {where}.\n"
        "KnowledgeLens indexes every *.md file below the configured docs folder "
        "(paths.docs_dir, default: data/labs).\n"
        "Fix - fetch the course labs first (see README.md, section 'Doc acquisition'):\n"
        f"    git clone --depth 1 {_COURSE_REPO} /tmp/csai302-course\n"
        "    mkdir -p data/labs && cp -r /tmp/csai302-course/labs/lab0[2-8] data/labs/\n"
        "or pass --docs-dir <folder containing .md files>."
    )


# --------------------------------------------------------------------------- #
# 2. Heading-aware section splitting
# --------------------------------------------------------------------------- #
def parse_markdown_sections(markdown: str) -> list[Section]:
    """Split Markdown into ``(breadcrumb, text)`` sections.

    Headings ``#``..``####`` open a new section; deeper ATX headings are kept as
    ordinary body lines.  Fenced code blocks (``` or ~~~, also indented) are
    copied verbatim and never interpreted as headings.  Text that appears
    before the first heading gets an empty breadcrumb.  Empty sections are
    dropped.
    """
    stack: dict[int, str] = {}
    sections: list[Section] = []
    body: list[str] = []
    breadcrumb = ""
    in_code = False
    fence_char = ""
    fence_len = 0

    def flush() -> None:
        nonlocal body
        text = "\n".join(body).strip()
        if text:
            sections.append(Section(breadcrumb, text))
        body = []

    for raw_line in markdown.splitlines():
        stripped = raw_line.strip()
        if in_code:
            body.append(raw_line)
            is_closing = (
                stripped
                and stripped[0] == fence_char
                and len(stripped) >= fence_len
                and set(stripped) == {fence_char}
            )
            if is_closing:
                in_code = False
            continue
        if stripped[:3] == "```" or stripped[:3] == "~~~":
            in_code = True
            fence_char = stripped[0]
            fence_len = len(stripped) - len(stripped.lstrip(fence_char))
            body.append(raw_line)
            continue
        heading = _HEADING_RE.match(raw_line)
        if heading:
            level = len(heading.group(1))
            title = _CLOSING_HASHES_RE.sub("", heading.group(2)).strip()
            if level <= MAX_HEADING_LEVEL and title:
                flush()
                stack[level] = title
                for deeper in [lvl for lvl in stack if lvl > level]:
                    del stack[deeper]
                breadcrumb = " > ".join(stack[lvl] for lvl in sorted(stack))
                continue
        body.append(raw_line)
    flush()
    return sections


# --------------------------------------------------------------------------- #
# 3. Adaptive sliding window
# --------------------------------------------------------------------------- #
def make_chunk(chunk_id: str, source_path: str, section: str, text: str) -> Chunk:
    """Build a chunk and derive ``embed_text`` from its section breadcrumb."""
    text = text.strip()
    if not text:
        raise ValueError(f"Refusing to create an empty chunk ({chunk_id}).")
    embed_text = f"[{section}]\n{text}" if section else text
    return Chunk(chunk_id=chunk_id, source_path=source_path, section=section, text=text, embed_text=embed_text)


def iter_windows(num_words: int, chunk_size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` word ranges covering ``0 .. num_words - 1``.

    The window holds ``chunk_size`` words and advances by
    ``step = max(1, chunk_size - overlap)``; the final window may be shorter.
    """
    step = max(1, chunk_size - overlap)
    start = 0
    while True:
        end = min(start + chunk_size, num_words)
        yield start, end
        if end >= num_words:
            return
        start += step


def chunk_id_for(base_id: str, index: int) -> str:
    """Build a chunk ID such as ``lab02_c007`` from a file stem and its zero-padded index."""
    return f"{base_id}_c{index:0{CHUNK_INDEX_PAD}d}"


def chunk_section(
    section: Section,
    base_id: str,
    source_path: str,
    chunk_size: int,
    overlap: int,
    start_index: int = 0,
) -> list[Chunk]:
    """Turn one section into one chunk (short) or several overlapping windows (long).

    ``start_index`` is the file-wide chunk counter so far; IDs are numbered
    ``start_index, start_index + 1, ...`` across the whole file.
    """
    section_name = section.breadcrumb or DEFAULT_SECTION
    text = section.text
    spans = [match.span() for match in _TOKEN_RE.finditer(text)]
    chunks: list[Chunk] = []
    if not spans:
        return chunks
    if len(spans) <= chunk_size:
        return [make_chunk(chunk_id_for(base_id, start_index), source_path, section_name, text)]
    for offset, (start, end) in enumerate(iter_windows(len(spans), chunk_size, overlap)):
        # Raw slice from the first to the last token keeps Markdown and code intact.
        window_text = text[spans[start][0] : spans[end - 1][1]]
        chunks.append(make_chunk(chunk_id_for(base_id, start_index + offset), source_path, section_name, window_text))
    return chunks


def sanitize_id_base(rel_path: str) -> str:
    """Sanitize a relative file path into the ID stem, e.g. ``lab02/README.md`` -> ``lab02_readme``."""
    stem = Path(rel_path).with_suffix("").as_posix()
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").lower() or "doc"


def chunk_file(path: str | Path, docs_dir: str | Path, chunk_size: int, overlap: int, base_id: str | None = None) -> list[Chunk]:
    """Chunk one Markdown file; ``base_id`` overrides the derived ID stem."""
    docs_dir = Path(docs_dir)
    rel_path = Path(path).resolve().relative_to(docs_dir.resolve()).as_posix()
    base_id = base_id or sanitize_id_base(rel_path)
    markdown = Path(path).read_text(encoding="utf-8", errors="replace")
    chunks: list[Chunk] = []
    for section in parse_markdown_sections(markdown):
        chunks.extend(chunk_section(section, base_id, rel_path, chunk_size, overlap, start_index=len(chunks)))
    return chunks


def chunk_text(markdown: str, base_id: str, chunk_size: int, overlap: int, source_path: str | None = None) -> list[Chunk]:
    """Chunk raw Markdown (mainly for tests and notebooks)."""
    source_path = source_path if source_path is not None else f"{base_id}.md"
    chunks: list[Chunk] = []
    for section in parse_markdown_sections(markdown):
        chunks.extend(chunk_section(section, base_id, source_path, chunk_size, overlap, start_index=len(chunks)))
    return chunks


def _validate_window(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer (got {chunk_size}).")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < chunk_size (got overlap={overlap}, chunk_size={chunk_size}).")


def chunk_corpus(docs_dir: str | Path, chunk_size: int, overlap: int, files: Iterable[Path] | None = None) -> list[Chunk]:
    """Chunk every Markdown file under ``docs_dir`` into deterministic, unique chunks."""
    _validate_window(chunk_size, overlap)
    root = Path(docs_dir)
    files = discover_markdown_files(root) if files is None else sorted(files, key=lambda p: p.relative_to(root).as_posix())
    used_bases: dict[str, int] = {}
    chunks: list[Chunk] = []
    for path in files:
        rel_path = path.relative_to(root).as_posix()
        base_id = sanitize_id_base(rel_path)
        # Different files can sanitize to the same stem (a-b/c.md vs a_b/c.md); keep IDs globally unique.
        if base_id in used_bases:
            used_bases[base_id] += 1
            base_id = f"{base_id}_{used_bases[base_id]}"
        else:
            used_bases[base_id] = 1
        chunks.extend(chunk_file(path, root, chunk_size, overlap, base_id=base_id))
    _assert_chunk_invariants(chunks)
    return chunks


def chunking_stats(files: list[Path], docs_dir: str | Path, chunks: list[Chunk], chunk_size: int, overlap: int) -> ChunkingStats:
    """Compute summary statistics for one chunk configuration."""
    num_sections = 0
    windowed = 0
    for path in files:
        markdown = path.read_text(encoding="utf-8", errors="replace")
        for section in parse_markdown_sections(markdown):
            words = section.text.split()
            if not words:
                continue
            num_sections += 1
            if len(words) > chunk_size:
                windowed += 1
    lengths = [len(chunk.text.split()) for chunk in chunks] or [0]
    return ChunkingStats(
        num_files=len(files),
        num_sections=num_sections,
        num_chunks=len(chunks),
        num_single_chunk_sections=num_sections - windowed,
        num_windowed_sections=windowed,
        min_words=min(lengths),
        max_words=max(lengths),
        mean_words=sum(lengths) / len(lengths),
    )


def _assert_chunk_invariants(chunks: list[Chunk]) -> None:
    ids = [chunk.chunk_id for chunk in chunks]
    if len(ids) != len(set(ids)):
        duplicates = sorted({cid for cid in ids if ids.count(cid) > 1})
        raise AssertionError(f"Chunk IDs are not globally unique: {duplicates[:5]}")
    for chunk in chunks:
        if not chunk.text.strip():
            raise AssertionError(f"Empty chunk produced: {chunk.chunk_id}")


def chunks_to_records(chunks: Iterable[Chunk]) -> list[dict]:
    return [chunk.to_dict() for chunk in chunks]


def chunks_from_records(records: Iterable[dict]) -> list[Chunk]:
    return [Chunk(**record) for record in records]
