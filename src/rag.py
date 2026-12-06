"""RAG pipeline: two-gate evidence filter, prompt builder, Groq/extractive generators, citation validator.

The flow of :func:`answer_question` is::

    question -> query vector -> top-k retrieval (exact or HNSW)
             -> Gate 1  (score)          -- abstain
             -> Gate 2a (lexical)        -- abstain
             -> numbered evidence prompt
             -> Groq LLM (``llama-3.1-8b-instant``) or offline extractive fallback
             -> Gate 2b (``INSUFFICIENT_EVIDENCE`` in the response)   -- abstain
             -> citation validation (hallucinated IDs stripped)       -- abstain if none remain

The two pre-generation gates are deliberately independent: a high cosine
score alone never counts as evidence, because an out-of-domain question can
still land near some passage in embedding space.  The second gate requires at
least one content word of the question to occur in (or share a four-character
prefix with a word of) the retrieved passages.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .config import get_setting
from .embeddings import Embedder, ZERO_NORM_EPS
from .exact_search import exact_knn
from .storage import LLM_CACHE_FILE, IndexBundle, LLMResponseCache, llm_cache_key

INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

#: Common English stopwords plus a few generic question verbs that carry no
#: topical content.  They are ignored by the lexical grounding gate.
STOPWORDS = frozenset(
    """
    a an the and or but nor so yet if then else than as at by for from in into onto of on off out
    over under to with without within via per
    i you he she it we they me him her us them my your his its our their mine yours theirs this that
    these those there here when where why what which who whom whichever whatever
    is are was were be been being am do does did done have has had having can could may might must
    shall should will would not no yes
    all any both each few more most other some such only own same too very just also
    about above after again against below between during through until up down
    explain explains explained describing described describe discusses discussed discuss
    compare compares compared comparison give gives given giving tell tells told show shows shown
    according example examples following follows follow used uses using use
    """.split()
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_-]+)\]")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TABLE_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[`])")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")

EXTRACTIVE_MAX_SENTENCES = 3
EXTRACTIVE_MAX_PAIRWISE_SIMILARITY = 0.85
MIN_SENTENCE_WORDS = 4
GROQ_TIMEOUT_SECONDS = 30.0

ABSTENTION_MESSAGES = {
    "empty_retrieval": (
        "INSUFFICIENT_EVIDENCE: the question could not be turned into a usable query vector "
        "(for example it contains no known words), so nothing was retrieved."
    ),
    "low_similarity": (
        "INSUFFICIENT_EVIDENCE: no course passage is similar enough to the question "
        "(best cosine similarity {top_score:.3f} is below the threshold {min_similarity:.2f})."
    ),
    "no_keyword_overlap": (
        "INSUFFICIENT_EVIDENCE: the retrieved passages do not contain any of the question's key terms, "
        "so they are not trusted as evidence for an answer."
    ),
    "generator_insufficient_evidence": (
        "INSUFFICIENT_EVIDENCE: the retrieved passages do not support an answer to this question "
        "(its premise may be false or unsupported by the course material)."
    ),
    "no_valid_citations": (
        "INSUFFICIENT_EVIDENCE: the generated answer cited none of the retrieved source passages, "
        "so it was discarded rather than shown as fact."
    ),
}


def abstention_message(reason: str, **values: Any) -> str:
    template = ABSTENTION_MESSAGES.get(reason, "INSUFFICIENT_EVIDENCE: no supported answer could be produced.")
    return template.format(**values)


# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #
@dataclass
class RetrievedChunk:
    chunk_id: str
    score: float
    rank: int  # 1-based position in the ranked list
    source_path: str
    section: str
    text: str

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "source_path": self.source_path,
            "section": self.section,
        }


@dataclass
class Prompt:
    system: str
    user: str

    @property
    def full(self) -> str:
        """Complete prompt text (system + user) - the unit that is hashed for the response cache."""
        return f"{self.system}\n\n{self.user}"

    @property
    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]


@dataclass
class GateResult:
    passed: bool
    gate: str | None = None  # "gate1_score" | "gate2a_lexical"
    reason: str | None = None  # "empty_retrieval" | "low_similarity" | "no_keyword_overlap"
    top_score: float = 0.0
    min_similarity: float = 0.0
    min_keyword_overlap: int = 1
    query_keywords: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "gate": self.gate,
            "reason": self.reason,
            "top_score": round(self.top_score, 4),
            "min_similarity": self.min_similarity,
            "min_keyword_overlap": self.min_keyword_overlap,
            "query_keywords": list(self.query_keywords),
            "matched_keywords": list(self.matched_keywords),
        }


@dataclass
class GenerationResult:
    text: str
    generator: str  # "groq" | "extractive"
    note: str  # how the text was produced, e.g. "api", "cache hit", "fallback: ...", "no API key"
    cache_hit: bool = False
    fallback_used: bool = False
    error: str | None = None


@dataclass
class RAGResult:
    question: str
    answer: str
    citations: list[str]
    abstained: bool
    abstention_reason: str | None
    retrieved: list[RetrievedChunk]
    gate: GateResult
    generator: str  # "groq" | "extractive" | "none" (never generated)
    generator_note: str
    cache_hit: bool
    prompt: Prompt | None
    method: str
    k: int
    raw_answer: str = ""
    stripped_citations: list[str] = field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    search_trace: dict | None = None  # HNSW traversal trace of the query (diagnostics)
    diagnostics: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        """``"abstained"`` or ``"supported"`` (answered with at least one validated citation)."""
        return "abstained" if self.abstained else "supported"

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "status": self.status,
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "answer": self.answer,
            "citations": list(self.citations),
            "stripped_citations": list(self.stripped_citations),
            "generator": self.generator,
            "generator_note": self.generator_note,
            "cache_hit": self.cache_hit,
            "method": self.method,
            "k": self.k,
            "gate": self.gate.to_dict(),
            "retrieved": [chunk.to_dict() for chunk in self.retrieved],
            "retrieval_ms": round(self.retrieval_ms, 3),
            "generation_ms": round(self.generation_ms, 3),
            "search_trace": self.search_trace,
            "diagnostics": list(self.diagnostics),
        }


# --------------------------------------------------------------------------- #
# Gates 1 and 2a: is there usable evidence at all?
# --------------------------------------------------------------------------- #
def extract_keywords(text: str) -> list[str]:
    """Lowercase alphanumeric words of length >= 3 that are not stopwords (order preserved, unique)."""
    keywords: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        if len(word) >= 3 and word not in STOPWORDS and word not in keywords:
            keywords.append(word)
    return keywords


def _lexically_matches(keyword: str, word: str) -> bool:
    """Exact match, or a shared four-character prefix (``index`` ~ ``indexing``)."""
    if keyword == word:
        return True
    return len(keyword) >= 4 and len(word) >= 4 and keyword[:4] == word[:4]


def lexical_grounding(question: str, retrieved: Sequence[RetrievedChunk]) -> tuple[list[str], list[str]]:
    """Return ``(query_keywords, matched_keywords)`` for the retrieved passages' text and section."""
    passage_words: set[str] = set()
    for chunk in retrieved:
        passage_words.update(_WORD_RE.findall(f"{chunk.section}\n{chunk.text}".lower()))
    query_keywords = extract_keywords(question)
    matched = [
        keyword
        for keyword in query_keywords
        if any(_lexically_matches(keyword, word) for word in passage_words)
    ]
    return query_keywords, matched


def check_evidence_gates(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    min_similarity: float,
    min_keyword_overlap: int,
) -> GateResult:
    """Apply Gate 1 (score) and Gate 2a (lexical grounding).

    Gate 1 abstains when nothing was retrieved or the best score is below
    ``min_similarity``.  Gate 2a abstains when fewer than ``min_keyword_overlap``
    content words of the question occur in the retrieved passages.
    """
    if not retrieved:
        return GateResult(False, "gate1_score", "empty_retrieval", min_similarity=min_similarity, min_keyword_overlap=min_keyword_overlap)
    top_score = float(retrieved[0].score)
    if top_score < min_similarity:
        return GateResult(
            False,
            "gate1_score",
            "low_similarity",
            top_score=top_score,
            min_similarity=min_similarity,
            min_keyword_overlap=min_keyword_overlap,
        )

    query_keywords, matched = lexical_grounding(question, retrieved)
    passed = len(matched) >= min_keyword_overlap
    return GateResult(
        passed,
        None if passed else "gate2a_lexical",
        None if passed else "no_keyword_overlap",
        top_score=top_score,
        min_similarity=min_similarity,
        min_keyword_overlap=min_keyword_overlap,
        query_keywords=query_keywords,
        matched_keywords=matched,
    )


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You are a precise teaching assistant for a database systems course. "
    "You answer questions using ONLY the numbered evidence blocks provided by the user.\n\n"
    "Rules:\n"
    "1. Use only facts that are explicitly stated in the evidence blocks. "
    "Never use outside knowledge and never guess.\n"
    "2. Cite every factual claim inline with the exact chunk ID of the supporting evidence block, "
    "in square brackets, for example [lab02_c001]. Copy the ID character for character from the "
    '"ID:" field. Never invent, shorten or alter an ID, and never cite the evidence number alone '
    "(write [lab02_c001], not [1]).\n"
    "3. If the evidence blocks do not contain enough information to answer the question, output the "
    "exact token INSUFFICIENT_EVIDENCE and nothing else.\n"
    "4. If the question presupposes a false or unsupported claim that the evidence does not confirm, "
    "do not answer it: output the exact token INSUFFICIENT_EVIDENCE and nothing else.\n"
    "5. Keep the answer short (at most four sentences) and do not mention the evidence blocks, "
    "these rules or the retrieval process."
)


def format_evidence_block(rank: int, chunk: RetrievedChunk) -> str:
    return (
        f"[{rank}] (ID: {chunk.chunk_id} | Source: {chunk.source_path} | Section: {chunk.section})\n"
        f"{chunk.text}"
    )


def build_prompt(question: str, retrieved: Sequence[RetrievedChunk]) -> Prompt:
    """Build the (system, user) prompt with one numbered evidence block per retrieved chunk."""
    blocks = "\n\n".join(format_evidence_block(rank, chunk) for rank, chunk in enumerate(retrieved, start=1))
    user = f"Question: {question}\n\nEvidence:\n{blocks}\n\nAnswer:"
    return Prompt(system=SYSTEM_PROMPT, user=user)


# --------------------------------------------------------------------------- #
# Citation validation (post-generation)
# --------------------------------------------------------------------------- #
def validate_citations(answer: str, retrieved_ids: Sequence[str]) -> tuple[str, list[str], list[str]]:
    """Keep ``[chunk_id]`` citations whose ID was retrieved; strip every other bracket.

    Returns ``(cleaned_answer, citations, stripped)`` where ``citations`` lists
    the valid IDs in order of first appearance and ``stripped`` lists the
    hallucinated or otherwise invalid IDs that were removed.
    """
    valid_ids = set(retrieved_ids)
    citations: list[str] = []
    stripped: list[str] = []

    def replace(match: re.Match) -> str:
        chunk_id = match.group(1)
        if chunk_id in valid_ids:
            if chunk_id not in citations:
                citations.append(chunk_id)
            return match.group(0)
        stripped.append(chunk_id)
        return ""

    cleaned = _CITATION_RE.sub(replace, answer)
    cleaned = re.sub(r"[ \t]+([,.;:!?)])", r"\1", cleaned)  # no space before punctuation
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return cleaned.strip(), citations, sorted(set(stripped))


# --------------------------------------------------------------------------- #
# Offline extractive generator
# --------------------------------------------------------------------------- #
def _clean_inline_markdown(text: str) -> str:
    text = _IMAGE_RE.sub("", text)
    text = _LINK_RE.sub(r"\1", text)
    return _BOLD_RE.sub(r"\1", text).strip()


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_BREAK_RE.split(text) if part and part.strip()]


def _merge_lead_ins(sentences: list[str]) -> list[str]:
    """Attach a lead-in fragment (ending in '?') to the sentence that answers it.

    Course notes often introduce a statement with a rhetorical question
    ("Why not store the file inside PostgreSQL? Large files make ..."); on its own
    the question is not a usable answer sentence.
    """
    merged: list[str] = []
    index = 0
    while index < len(sentences):
        current = sentences[index]
        while current.endswith("?") and index + 1 < len(sentences):
            index += 1
            current = f"{current} {sentences[index]}"
        merged.append(current)
        index += 1
    return merged


def iter_text_units(text: str) -> list[str]:
    """Split a chunk into prose units: paragraphs, list items and table rows (code is skipped)."""
    units: list[str] = []
    buffer: list[str] = []
    in_code = False

    def flush() -> None:
        if buffer:
            units.append(" ".join(part.strip() for part in buffer))
            buffer.clear()

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            flush()
            in_code = not in_code
            continue
        if in_code or not stripped:
            flush()
            continue
        if stripped.startswith("#"):  # deeper ATX headings are body text, not evidence
            flush()
            continue
        stripped = re.sub(r"^>\s?", "", stripped)  # blockquote marker
        if stripped.startswith("|") and stripped.endswith("|"):
            flush()
            if not _TABLE_SEPARATOR_RE.match(stripped):
                units.append(stripped)
            continue
        if _LIST_ITEM_RE.match(raw_line):
            flush()
            buffer.append(_LIST_ITEM_RE.sub("", raw_line))
            continue
        buffer.append(stripped)  # paragraph line or list-item continuation
    flush()
    return units


def split_sentences(text: str) -> list[str]:
    """Sentence candidates for the extractive generator (prose, list items and table rows)."""
    sentences: list[str] = []
    for unit in iter_text_units(text):
        candidate = _clean_inline_markdown(unit)
        if unit.strip().startswith("|"):
            parts = [candidate]  # a table row is kept whole
        else:
            parts = _merge_lead_ins(_split_sentences(candidate))
        for sentence in parts:
            sentence = sentence.strip()
            if len(sentence.split()) >= MIN_SENTENCE_WORDS and re.search(r"[A-Za-z]", sentence):
                sentences.append(sentence)
    return sentences


def extractive_answer(
    query_vec: np.ndarray,
    retrieved: Sequence[RetrievedChunk],
    embedder: Embedder,
    min_similarity: float,
    max_sentences: int = EXTRACTIVE_MAX_SENTENCES,
    max_pairwise_similarity: float = EXTRACTIVE_MAX_PAIRWISE_SIMILARITY,
) -> str | None:
    """Pick the most relevant, non-redundant evidence sentences and cite them.

    Returns ``None`` when no sentence reaches ``min_similarity``; the caller
    turns that into ``INSUFFICIENT_EVIDENCE``.
    """
    tagged: list[tuple[str, str]] = []  # (chunk_id, sentence)
    for chunk in retrieved:
        tagged.extend((chunk.chunk_id, sentence) for sentence in split_sentences(chunk.text))
    if not tagged:
        return None
    vectors = embedder.embed_documents([sentence for _, sentence in tagged])
    if float(np.linalg.norm(query_vec)) < ZERO_NORM_EPS:
        return None
    scores = vectors @ np.asarray(query_vec, dtype=np.float32)

    selected: list[int] = []
    for index in sorted(range(len(tagged)), key=lambda i: (-float(scores[i]), tagged[i][1])):
        if float(scores[index]) < min_similarity:
            break
        if all(float(vectors[index] @ vectors[other]) <= max_pairwise_similarity for other in selected):
            selected.append(index)
            if len(selected) >= max_sentences:
                break
    if not selected:
        return None
    # Present the chosen sentences in evidence order (chunk rank, then position in the chunk).
    return "\n".join(f"{tagged[index][1]} [{tagged[index][0]}]" for index in sorted(selected))


# --------------------------------------------------------------------------- #
# Groq LLM generator (with response cache and graceful fallback)
# --------------------------------------------------------------------------- #
def resolve_api_key(generator_config: Mapping[str, Any]) -> str | None:
    """Read the API key from ``.env`` or the OS environment; never from ``config.yaml``."""
    from dotenv import load_dotenv

    load_dotenv()  # .env found from the calling code upwards
    load_dotenv(Path.cwd() / ".env")  # and the one in the working directory (python main.py at the project root)
    env_name = get_setting(generator_config, "api_key_env", "GROQ_API_KEY")
    value = (os.getenv(env_name) or "").strip()
    if not value or value.lower() in {"your_key_here", "changeme"}:
        return None
    return value


def call_groq(
    messages: list[dict[str, str]],
    *,
    api_key: str,
    base_url: str = GROQ_BASE_URL,
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.1,
    max_tokens: int = 300,
) -> str:
    """One chat completion through the OpenAI-compatible Groq endpoint."""
    import openai

    client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=GROQ_TIMEOUT_SECONDS, max_retries=1)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    text = (response.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("Groq returned an empty completion.")
    return text


def generate_answer(
    query_vec: np.ndarray,
    retrieved: Sequence[RetrievedChunk],
    prompt: Prompt,
    *,
    generator_config: Mapping[str, Any],
    embedder: Embedder,
    min_similarity: float,
    mode: str | None = None,
    use_cache: bool | None = None,
    api_key: str | None = None,
    llm_cache: LLMResponseCache | None = None,
    generator_stub: Callable[[list[dict[str, str]]], str] | None = None,
) -> GenerationResult:
    """Generate an answer, preferring the Groq LLM and falling back to extraction.

    ``generator_stub`` replaces the network call (tests and local fake servers);
    when it is ``None`` the real Groq client is used.
    """
    mode = mode if mode is not None else get_setting(generator_config, "mode", "auto")
    base_url = get_setting(generator_config, "base_url", GROQ_BASE_URL)
    model = get_setting(generator_config, "model", "llama-3.1-8b-instant")
    temperature = float(get_setting(generator_config, "temperature", 0.1))
    max_tokens = int(get_setting(generator_config, "max_tokens", 300))
    cache_enabled = get_setting(generator_config, "use_cache", True) if use_cache is None else bool(use_cache)
    # An empty LLMResponseCache is falsy (it defines __len__), so test for None explicitly.
    cache = llm_cache if llm_cache is not None else LLMResponseCache(Path("cache") / LLM_CACHE_FILE, enabled=cache_enabled)
    cache.enabled = cache_enabled

    def extractive(note: str, *, fallback_used: bool, error: str | None = None) -> GenerationResult:
        text = extractive_answer(query_vec, retrieved, embedder, min_similarity)
        if text is None:
            text = INSUFFICIENT_EVIDENCE
        return GenerationResult(text, "extractive", note, fallback_used=fallback_used, error=error)

    api_key = resolve_api_key(generator_config) if api_key is None and mode == "auto" else api_key
    if mode == "auto" and api_key:
        key = llm_cache_key("groq", base_url, model, temperature, prompt.full)
        cached = cache.get(key)
        if cached is not None:
            return GenerationResult(cached, "groq", "cache hit", cache_hit=True)
        try:
            if generator_stub is not None:
                text = generator_stub(prompt.messages)
            else:
                text = call_groq(
                    prompt.messages,
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
        except Exception as exc:  # network, authentication, rate limit, model errors, timeouts, ...
            message = str(exc).replace(api_key, "***")  # the key must never reach a note, log or report
            error = f"{type(exc).__name__}: {message[:200]}"
            return extractive(f"fallback: Groq call failed ({error})", fallback_used=True, error=error)
        if not text.strip():
            error = "RuntimeError: Groq returned an empty completion."
            return extractive(f"fallback: Groq call failed ({error})", fallback_used=True, error=error)
        cache.set(key, text, model=model, base_url=base_url)
        return GenerationResult(text, "groq", "api")

    note = "extractive-only mode" if mode == "extractive" else f"fallback: {get_setting(generator_config, 'api_key_env', 'GROQ_API_KEY')} is not set"
    return extractive(note, fallback_used=mode == "auto")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def describe_generator(generator_config: Mapping[str, Any], *, cache_enabled: bool = True) -> str:
    """One line about the generator mode, the API key state and the response cache - never the key itself."""
    mode = get_setting(generator_config, "mode", "auto")
    env_name = get_setting(generator_config, "api_key_env", "GROQ_API_KEY")
    cache = "response cache on" if cache_enabled else "response cache off"
    if mode == "extractive":
        return f"extractive-only (LLM skipped) | {cache}"
    key_state = f"{env_name} is set, Groq LLM first" if resolve_api_key(generator_config) else f"{env_name} is not set, extractive fallback"
    return f"auto ({key_state}) | {cache}"


def describe_search_trace(trace: Mapping[str, Any], num_nodes: int) -> list[str]:
    """Human-readable version of an HNSW query trace (one bullet per stage)."""
    if not trace or trace.get("entry_point_id") is None:
        return ["- No traversal: the query vector is degenerate or the index is empty."]
    lines = [
        f"- Entry point: node {trace['entry_point_id']}, the node with the highest level (layer {trace['entry_point_level']})."
    ]
    transitions = trace.get("layer_transitions") or []
    if not transitions:
        lines.append("- Upper layers: none, the entry point already sits on layer 0.")
    for item in transitions:
        path = " -> ".join(str(node) for node in item["path"])
        lines.append(
            f"- Layer {item['layer']}: greedy descent starting at node {item['start_node']}, "
            f"{item['num_hops']} hop(s) along {path}, ending at node {item['exit_node']} "
            f"(similarity {item['exit_score']:.4f}) where no neighbour is closer."
        )
    filled = trace.get("exact_fallback_filled") or 0
    lines.append(
        f"- Layer 0: best-first beam search with ef={trace['ef_search']} visited {trace['layer0_visited_count']} "
        f"of {num_nodes} nodes and computed {trace['similarity_computations']} similarities; "
        f"{len(trace.get('final_candidates') or [])} candidates were kept and the best {trace['k']} returned"
        + (f"; {filled} slot(s) had to be completed by exact search." if filled else ".")
    )
    return lines


def retrieve(
    bundle: IndexBundle,
    query_vec: np.ndarray,
    method: str = "hnsw",
    k: int = 5,
    ef: int | None = None,
) -> tuple[list[tuple[str, float]], Any]:
    """Top-``k`` ``(chunk_id, score)`` pairs by exact or HNSW search.

    Returns ``(hits, trace)``; ``trace`` is the HNSW :class:`SearchTrace` for
    HNSW queries (``None`` for exact search and for degenerate queries).
    """
    k = min(int(k), bundle.num_chunks)
    if method == "exact":
        return exact_knn(query_vec, bundle.embeddings, bundle.chunk_ids, k), None
    if method == "hnsw":
        if float(np.linalg.norm(query_vec)) < ZERO_NORM_EPS:
            return [], None  # keep the beam search away from degenerate queries
        return bundle.hnsw.search(query_vec, k, ef=ef, record_trace=True)
    raise ValueError(f"Unknown search method {method!r}; expected 'exact' or 'hnsw'.")


def answer_question(
    bundle: IndexBundle,
    question: str,
    config: Mapping[str, Any],
    *,
    method: str | None = None,
    k: int | None = None,
    min_similarity: float | None = None,
    mode: str | None = None,
    use_cache: bool | None = None,
    api_key: str | None = None,
    generator_stub: Callable[[list[dict[str, str]]], str] | None = None,
    llm_cache: LLMResponseCache | None = None,
) -> RAGResult:
    """Run the full pipeline for one question and return a validated :class:`RAGResult`."""
    method = method if method is not None else get_setting(config, "search.default_method", "hnsw")
    k = int(k if k is not None else get_setting(config, "search.default_k", 5))
    ef = get_setting(config, "search.hnsw_ef", None)
    min_similarity = float(
        min_similarity if min_similarity is not None else get_setting(config, "rag.min_similarity", 0.35)
    )
    min_keyword_overlap = int(get_setting(config, "rag.min_keyword_overlap", 1))
    generator_config = get_setting(config, "generator", {}) or {}
    if llm_cache is None:  # shared across questions so repeated prompts are served from disk
        llm_cache = LLMResponseCache(Path(get_setting(config, "paths.cache_dir", "cache")) / LLM_CACHE_FILE)

    started = time.perf_counter()
    query_vec = bundle.embedder.embed_query(question)
    hits, search_trace = retrieve(bundle, query_vec, method=method, k=k, ef=ef)
    retrieved = [
        RetrievedChunk(
            chunk_id=chunk_id,
            score=float(score),
            rank=rank,
            source_path=bundle.chunk_by_id(chunk_id).source_path,
            section=bundle.chunk_by_id(chunk_id).section,
            text=bundle.chunk_by_id(chunk_id).text,
        )
        for rank, (chunk_id, score) in enumerate(hits, start=1)
    ]
    retrieval_ms = (time.perf_counter() - started) * 1000.0
    trace_dict = search_trace.to_dict() if search_trace is not None else None
    if trace_dict is not None:
        trace_dict["num_nodes"] = bundle.num_chunks

    def finish(result: RAGResult) -> RAGResult:
        result.search_trace = trace_dict
        result.diagnostics = diagnose(result, min_similarity)
        return result

    def abstain(reason: str, generation: GenerationResult | None = None, prompt: Prompt | None = None) -> RAGResult:
        values = {"top_score": gate.top_score, "min_similarity": min_similarity}
        return finish(
            RAGResult(
                question=question,
                answer=abstention_message(reason, **values),
                citations=[],
                abstained=True,
                abstention_reason=reason,
                retrieved=retrieved,
                gate=gate,
                generator=generation.generator if generation else "none",
                generator_note=generation.note if generation else "not attempted",
                cache_hit=generation.cache_hit if generation else False,
                prompt=prompt,
                method=method,
                k=k,
                raw_answer=generation.text if generation else "",
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
            )
        )

    gate = check_evidence_gates(question, retrieved, min_similarity, min_keyword_overlap)
    generation_ms = 0.0
    if not gate.passed:
        return abstain(gate.reason or "no_keyword_overlap")

    prompt = build_prompt(question, retrieved)
    started = time.perf_counter()
    generation = generate_answer(
        query_vec,
        retrieved,
        prompt,
        generator_config=generator_config,
        embedder=bundle.embedder,
        min_similarity=min_similarity,
        mode=mode,
        use_cache=use_cache,
        api_key=api_key,
        llm_cache=llm_cache,
        generator_stub=generator_stub,
    )
    generation_ms = (time.perf_counter() - started) * 1000.0

    # Gate 2b: the generator itself declares the evidence insufficient.
    if INSUFFICIENT_EVIDENCE in generation.text:
        return abstain("generator_insufficient_evidence", generation, prompt)

    cleaned, citations, stripped = validate_citations(generation.text, [chunk.chunk_id for chunk in retrieved])
    if not citations:
        result = abstain("no_valid_citations", generation, prompt)
        result.stripped_citations = stripped
        return result

    return finish(
        RAGResult(
            question=question,
            answer=cleaned,
            citations=citations,
            abstained=False,
            abstention_reason=None,
            retrieved=retrieved,
            gate=gate,
            generator=generation.generator,
            generator_note=generation.note,
            cache_hit=generation.cache_hit,
            prompt=prompt,
            method=method,
            k=k,
            raw_answer=generation.text,
            stripped_citations=stripped,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )
    )


def diagnose(result: RAGResult, min_similarity: float) -> list[str]:
    """Explain the outcome stage by stage (retrieval vs. grounding vs. generation)."""
    lines: list[str] = []
    scores = [chunk.score for chunk in result.retrieved]
    if result.retrieved:
        above = sum(1 for score in scores if score >= min_similarity)
        lines.append(
            f"RETRIEVAL: {len(result.retrieved)} chunk(s) via {result.method} in {result.retrieval_ms:.1f} ms; "
            f"top-1 cosine {scores[0]:.3f}; {above}/{len(result.retrieved)} above the {min_similarity:.2f} threshold."
        )
    else:
        lines.append("RETRIEVAL: no chunk retrieved (degenerate query vector).")

    reason = result.abstention_reason
    if reason in {"empty_retrieval", "low_similarity"}:
        lines.append(
            "DIAGNOSIS: retrieval problem - nothing similar enough was found. The question is probably outside "
            "the corpus or phrased too far from every passage; generation was not attempted."
        )
    elif reason == "no_keyword_overlap":
        gate = result.gate
        shown = ", ".join(gate.query_keywords[:6]) or "none"
        lines.append(
            f"DIAGNOSIS: grounding problem - the passages are close in embedding space but share none of the "
            f"question's key terms ({shown}); treated as a semantic false positive."
        )
    elif reason == "generator_insufficient_evidence":
        lines.append(
            f"RETRIEVAL: evidence was accepted by both gates. GENERATION: the {result.generator} generator "
            "reported INSUFFICIENT_EVIDENCE, i.e. it judged the answer unsupported or the premise false."
        )
    elif reason == "no_valid_citations":
        stripped = ", ".join(result.stripped_citations[:6]) or "none"
        lines.append(
            f"DIAGNOSIS: generation problem - the {result.generator} answer cited no retrieved chunk "
            f"(invalid brackets stripped: {stripped}); the answer was discarded."
        )
    elif result.abstained:
        lines.append(f"DIAGNOSIS: abstained ({reason}).")
    else:
        note = " (served from the response cache)" if result.cache_hit else ""
        stripped = f"; invalid citation(s) stripped: {', '.join(result.stripped_citations)}" if result.stripped_citations else ""
        lines.append(
            f"GENERATION: {result.generator} produced the answer{note}; {len(result.citations)} citation(s) "
            f"resolved to retrieved chunks{stripped}."
        )
    return lines
