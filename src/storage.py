"""Local disk caches.

Two kinds of cache live under ``paths.cache_dir`` (default ``cache/``):

* The **vector DB cache** - one folder per corpus/index configuration, named
  after a SHA-256 fingerprint of (sorted file paths + sizes + mtimes,
  ``chunk_size``, ``overlap``, embedding backend, embedding model, ``hnsw_m``
  and ``seed``).  It stores ``chunks.json``, ``embeddings.npy``,
  ``hnsw_index.pkl`` and, for the TF-IDF backend, ``tfidf.pkl``.  A change to
  any fingerprinted input therefore yields a different folder instead of
  silently reusing a stale index.
* The **LLM response cache** - ``llm_responses.json``, keyed by the SHA-256 of
  (mode, base_url, model, temperature, full prompt).

The module also owns ``build_or_load_index``, which turns a docs folder into an
:class:`IndexBundle` either from the cache or from scratch, plus a few small
helpers for writing experiment results and auto-populating ``REPORT.md``.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .chunking import Chunk, chunk_corpus, chunks_from_records, chunks_to_records, discover_markdown_files
from .config import get_setting
from .embeddings import Embedder, TfidfEmbedder, create_embedder
from .hnsw import HNSWIndex

INDEX_FORMAT_VERSION = 1
CHUNKS_FILE = "chunks.json"
EMBEDDINGS_FILE = "embeddings.npy"
HNSW_FILE = "hnsw_index.pkl"
TFIDF_FILE = "tfidf.pkl"
META_FILE = "meta.json"
LLM_CACHE_FILE = "llm_responses.json"
LLM_CACHE_VERSION = 1


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_atomic(path: Path, writer: Callable[[Any], None], mode: str = "w") -> None:
    """Write through a temp file and ``os.replace`` so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open(mode, **({"encoding": "utf-8"} if "b" not in mode else {})) as handle:
        writer(handle)
    os.replace(tmp_path, path)


# --------------------------------------------------------------------------- #
# Fingerprint
# --------------------------------------------------------------------------- #
def compute_fingerprint(
    files: Sequence[Path],
    docs_dir: str | Path,
    chunk_size: int,
    overlap: int,
    backend: str,
    model_name: str,
    hnsw_m: int,
    seed: int,
) -> tuple[str, dict]:
    """Return ``(sha256_hex, inputs)`` for one corpus/index configuration."""
    root = Path(docs_dir)
    file_entries = []
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        stat = path.stat()
        file_entries.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": int(stat.st_size),
                "mtime": int(stat.st_mtime),
            }
        )
    inputs = {
        "files": file_entries,
        "chunk_size": int(chunk_size),
        "overlap": int(overlap),
        "embedding_backend": backend,
        "embedding_model": model_name,
        "hnsw_m": int(hnsw_m),
        "seed": int(seed),
    }
    serialized = json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest(), inputs


# --------------------------------------------------------------------------- #
# Vector DB cache
# --------------------------------------------------------------------------- #
class VectorDBCache:
    """Reads and writes ``cache_dir/<fingerprint>/`` bundles."""

    REQUIRED_FILES = (CHUNKS_FILE, EMBEDDINGS_FILE, HNSW_FILE)

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir)

    def dir_for(self, fingerprint: str) -> Path:
        return self.root / fingerprint

    def exists(self, fingerprint: str) -> bool:
        bundle_dir = self.dir_for(fingerprint)
        if not (bundle_dir / META_FILE).is_file():  # meta is written last
            return False
        return all((bundle_dir / name).is_file() for name in self.REQUIRED_FILES)

    def save(
        self,
        fingerprint: str,
        *,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        hnsw_index: HNSWIndex,
        tfidf_embedder: TfidfEmbedder | None,
        fingerprint_inputs: Mapping[str, Any],
        extra_meta: Mapping[str, Any] | None = None,
    ) -> Path:
        bundle_dir = self.dir_for(fingerprint)
        bundle_dir.mkdir(parents=True, exist_ok=True)
        (bundle_dir / META_FILE).unlink(missing_ok=True)  # invalidate while rewriting
        _write_atomic(
            bundle_dir / CHUNKS_FILE,
            lambda handle: json.dump(chunks_to_records(chunks), handle, ensure_ascii=False),
        )
        with open(bundle_dir / EMBEDDINGS_FILE, "wb") as handle:
            np.save(handle, np.asarray(embeddings, dtype=np.float32))
        with open(bundle_dir / HNSW_FILE, "wb") as handle:
            pickle.dump(hnsw_index, handle, protocol=pickle.HIGHEST_PROTOCOL)
        if tfidf_embedder is not None:
            with open(bundle_dir / TFIDF_FILE, "wb") as handle:
                pickle.dump(tfidf_embedder, handle, protocol=pickle.HIGHEST_PROTOCOL)
        meta = {
            "format_version": INDEX_FORMAT_VERSION,
            "fingerprint": fingerprint,
            "created_at": _utc_now(),
            "num_chunks": len(chunks),
            "dim": int(np.asarray(embeddings).shape[1]),
            "files": sorted(p.name for p in bundle_dir.iterdir() if p.name != META_FILE),
            "fingerprint_inputs": dict(fingerprint_inputs),
            **dict(extra_meta or {}),
        }
        _write_atomic(bundle_dir / META_FILE, lambda handle: json.dump(meta, handle, indent=2, ensure_ascii=False))
        return bundle_dir

    def load(self, fingerprint: str) -> dict[str, Any] | None:
        """Load a bundle, or return ``None`` when it is missing or unreadable."""
        if not self.exists(fingerprint):
            return None
        bundle_dir = self.dir_for(fingerprint)
        try:
            with open(bundle_dir / META_FILE, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            if meta.get("format_version") != INDEX_FORMAT_VERSION:
                return None
            with open(bundle_dir / CHUNKS_FILE, "r", encoding="utf-8") as handle:
                chunks = chunks_from_records(json.load(handle))
            embeddings = np.load(bundle_dir / EMBEDDINGS_FILE)
            # Only ever unpickle caches that KnowledgeLens itself wrote under cache_dir.
            with open(bundle_dir / HNSW_FILE, "rb") as handle:
                hnsw_index = pickle.load(handle)
            tfidf_embedder = None
            if (bundle_dir / TFIDF_FILE).is_file():
                with open(bundle_dir / TFIDF_FILE, "rb") as handle:
                    tfidf_embedder = pickle.load(handle)
            if not (len(chunks) == embeddings.shape[0] == hnsw_index.num_nodes):
                return None
            return {
                "meta": meta,
                "chunks": chunks,
                "embeddings": np.asarray(embeddings, dtype=np.float32),
                "hnsw_index": hnsw_index,
                "tfidf_embedder": tfidf_embedder,
                "cache_dir": bundle_dir,
            }
        except Exception:  # corrupt/truncated cache from an interrupted run: rebuild instead of crashing
            return None


# --------------------------------------------------------------------------- #
# LLM response cache
# --------------------------------------------------------------------------- #
def llm_cache_key(mode: str, base_url: str, model: str, temperature: float, full_prompt: str) -> str:
    """SHA-256 over ``(mode, base_url, model, temperature, full_prompt)``."""
    payload = json.dumps(
        [mode, base_url, model, float(temperature), full_prompt], ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMResponseCache:
    """A small JSON store mapping prompt hashes to cached LLM responses."""

    def __init__(self, path: str | Path, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"version": LLM_CACHE_VERSION, "responses": {}}
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return {"version": LLM_CACHE_VERSION, "responses": {}}
        if not isinstance(data, dict) or not isinstance(data.get("responses"), dict):
            return {"version": LLM_CACHE_VERSION, "responses": {}}
        return data

    def get(self, key: str) -> str | None:
        if not self.enabled:
            return None
        entry = self._read()["responses"].get(key)
        return entry.get("response") if isinstance(entry, dict) else None

    def set(self, key: str, response: str, **details: Any) -> None:
        if not self.enabled:
            return
        data = self._read()
        data["responses"][key] = {"response": response, "created_at": _utc_now(), **details}
        _write_atomic(self.path, lambda handle: json.dump(data, handle, ensure_ascii=False, indent=2))

    def __len__(self) -> int:
        return len(self._read()["responses"])


# --------------------------------------------------------------------------- #
# Index bundle: build or load
# --------------------------------------------------------------------------- #
@dataclass
class IndexBundle:
    """Everything needed to answer questions over one corpus configuration."""

    chunks: list[Chunk]
    chunk_ids: list[str]
    embeddings: np.ndarray  # (N, D) float32, L2-normalized
    hnsw: HNSWIndex
    embedder: Embedder  # fitted TF-IDF embedder, or the stateless FastEmbed embedder
    fingerprint: str
    fingerprint_inputs: dict = field(default_factory=dict)
    cache_dir: Path | None = None  # bundle folder when persisted, None with --no-cache
    loaded_from_cache: bool = False
    chunk_size: int = 0
    overlap: int = 0
    backend: str = ""
    model_name: str = ""
    num_files: int = 0
    build_seconds: float = 0.0

    @property
    def num_chunks(self) -> int:
        return len(self.chunk_ids)

    def chunk_by_id(self, chunk_id: str) -> Chunk:
        return self._by_id[chunk_id]

    def __post_init__(self) -> None:
        self._by_id = {chunk.chunk_id: chunk for chunk in self.chunks}


def _log(log: Callable[[str], None] | None, message: str) -> None:
    if log is not None:
        log(message)


def build_or_load_index(
    config: Mapping[str, Any],
    *,
    docs_dir: str | Path | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
    rebuild: bool = False,
    use_cache: bool = True,
    log: Callable[[str], None] | None = None,
) -> IndexBundle:
    """Return an :class:`IndexBundle` for ``docs_dir``, using the disk cache when valid.

    ``rebuild`` ignores an existing cached index and overwrites it; ``use_cache``
    (``--no-cache``) neither reads nor writes the vector DB cache.
    """
    docs_dir = Path(docs_dir if docs_dir is not None else get_setting(config, "paths.docs_dir", "data/labs"))
    chunk_size = int(chunk_size if chunk_size is not None else get_setting(config, "chunking.chunk_size", 150))
    overlap = int(overlap if overlap is not None else get_setting(config, "chunking.overlap", 30))
    backend = get_setting(config, "embedding.backend", "fastembed")
    model_name = get_setting(config, "embedding.model_name", "BAAI/bge-small-en-v1.5")
    hnsw_m = int(get_setting(config, "search.hnsw_m", 16))
    hnsw_ef = int(get_setting(config, "search.hnsw_ef", 50))
    seed = int(get_setting(config, "search.seed", 42))
    cache = VectorDBCache(get_setting(config, "paths.cache_dir", "cache"))

    files = discover_markdown_files(docs_dir)
    fingerprint, fingerprint_inputs = compute_fingerprint(
        files, docs_dir, chunk_size, overlap, backend, model_name, hnsw_m, seed
    )
    cache_dir = cache.dir_for(fingerprint)
    _log(log, f"[index] docs={docs_dir} files={len(files)} chunk_size={chunk_size} overlap={overlap} backend={backend}")
    _log(log, f"[index] fingerprint={fingerprint[:16]}...")

    if use_cache and not rebuild:
        cached = cache.load(fingerprint)
        if cached is not None:
            hnsw_index = cached["hnsw_index"]
            hnsw_index.default_ef = hnsw_ef  # ef is a query-time setting and not part of the fingerprint
            if backend == "tfidf" and cached["tfidf_embedder"] is None:
                _log(log, "[index] cached bundle lacks tfidf.pkl -> rebuilding")
            else:
                embedder = cached["tfidf_embedder"] if backend == "tfidf" else create_embedder(backend, model_name)
                _log(log, f"[index] loaded cached index ({hnsw_index.num_nodes} chunks) from {cache_dir}")
                return IndexBundle(
                    chunks=cached["chunks"],
                    chunk_ids=[chunk.chunk_id for chunk in cached["chunks"]],
                    embeddings=cached["embeddings"],
                    hnsw=hnsw_index,
                    embedder=embedder,
                    fingerprint=fingerprint,
                    fingerprint_inputs=fingerprint_inputs,
                    cache_dir=cache_dir,
                    loaded_from_cache=True,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    backend=backend,
                    model_name=model_name,
                    num_files=len(files),
                )
        _log(log, "[index] no usable cached index -> building")
    elif rebuild:
        _log(log, "[index] --rebuild-index -> building")

    started = time.perf_counter()
    chunks = chunk_corpus(docs_dir, chunk_size, overlap, files=files)
    if backend == "tfidf":
        embedder = TfidfEmbedder().fit([chunk.embed_text for chunk in chunks])
    else:
        embedder = create_embedder(backend, model_name)
    embeddings = embedder.embed_documents([chunk.embed_text for chunk in chunks])
    if embeddings.shape[0] != len(chunks):
        raise RuntimeError(f"Embedder returned {embeddings.shape[0]} vectors for {len(chunks)} chunks.")
    hnsw_index = HNSWIndex(embeddings, [chunk.chunk_id for chunk in chunks], m=hnsw_m, default_ef=hnsw_ef, seed=seed)
    elapsed = time.perf_counter() - started
    _log(log, f"[index] built {len(chunks)} chunks, dim={embeddings.shape[1]}, layers={hnsw_index.level_histogram()} in {elapsed:.2f}s")

    persisted_dir = None
    if use_cache:
        persisted_dir = cache.save(
            fingerprint,
            chunks=chunks,
            embeddings=embeddings,
            hnsw_index=hnsw_index,
            tfidf_embedder=embedder if backend == "tfidf" else None,
            fingerprint_inputs=fingerprint_inputs,
            extra_meta={"build_seconds": round(elapsed, 3), "num_files": len(files)},
        )
        _log(log, f"[index] cached to {persisted_dir}")
    else:
        _log(log, "[index] --no-cache: index kept in memory only")
    return IndexBundle(
        chunks=chunks,
        chunk_ids=[chunk.chunk_id for chunk in chunks],
        embeddings=embeddings,
        hnsw=hnsw_index,
        embedder=embedder,
        fingerprint=fingerprint,
        fingerprint_inputs=fingerprint_inputs,
        cache_dir=persisted_dir,
        loaded_from_cache=False,
        chunk_size=chunk_size,
        overlap=overlap,
        backend=backend,
        model_name=model_name,
        num_files=len(files),
        build_seconds=elapsed,
    )


# --------------------------------------------------------------------------- #
# Results and report persistence
# --------------------------------------------------------------------------- #
def save_json(path: str | Path, payload: Any) -> Path:
    """Pretty-print ``payload`` as JSON to ``path`` (atomically)."""
    path = Path(path)
    _write_atomic(path, lambda handle: json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default))
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def render_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], align: str | None = None) -> str:
    """Render a GitHub-flavored Markdown table; cells are escaped and pipes sanitized."""
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(cell(header) for header in headers) + " |"]
    separators = [":---"] + ["---"] * (len(headers) - 1) if align == "left" else ["---"] * len(headers)
    lines.append("|" + "|".join(separators) + "|")
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"Row has {len(row)} cells but the table has {len(headers)} columns.")
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def replace_report_section(report_path: str | Path, section_id: str, content: str) -> bool:
    """Replace the body between ``<!-- BEGIN:section_id -->`` and ``<!-- END:section_id -->``.

    Returns ``False`` (and leaves the file untouched) when the markers are absent.
    """
    report_path = Path(report_path)
    begin, end = f"<!-- BEGIN:{section_id} -->", f"<!-- END:{section_id} -->"
    if not report_path.is_file():
        return False
    text = report_path.read_text(encoding="utf-8")
    if begin not in text or end not in text:
        return False
    before, rest = text.split(begin, 1)
    _, after = rest.split(end, 1)
    updated = f"{before}{begin}\n{content.strip()}\n{end}{after}"
    if updated != text:
        _write_atomic(report_path, lambda handle: handle.write(updated))
    return True
