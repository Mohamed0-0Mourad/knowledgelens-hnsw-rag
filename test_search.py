#!/usr/bin/env python3
"""Pytest suite for KnowledgeLens.

Every test runs offline: no model download and no network access. The dense
embedder is replaced by a deterministic hashing embedder, the language model by
a stub or by a local fake OpenAI-compatible HTTP server, and the command line
is exercised end to end with the TF-IDF backend on a temporary corpus.

Run from the project root:

    python -m pytest test_search.py -q
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import benchmark  # noqa: E402
import evaluate_rag  # noqa: E402
import main  # noqa: E402
from src.chunking import (  # noqa: E402
    CorpusNotFoundError,
    chunk_corpus,
    chunk_text,
    discover_markdown_files,
    iter_windows,
    sanitize_id_base,
)
from src.config import (  # noqa: E402
    apply_cli_overrides,
    get_setting,
    load_config,
    set_setting,
    validate_benchmark_config,
)
from src.embeddings import l2_normalize  # noqa: E402
from src.exact_search import exact_knn  # noqa: E402
from src.hnsw import HNSWIndex  # noqa: E402
from src.rag import (  # noqa: E402
    INSUFFICIENT_EVIDENCE,
    RetrievedChunk,
    _lexically_matches,
    answer_question,
    build_prompt,
    call_groq,
    check_evidence_gates,
    extract_keywords,
    generate_answer,
    retrieve,
    validate_citations,
)
from src.storage import IndexBundle, LLMResponseCache, compute_fingerprint, llm_cache_key  # noqa: E402

# --------------------------------------------------------------------------- #
# Test doubles and fixtures
# --------------------------------------------------------------------------- #
class HashingEmbedder:
    """Deterministic stand-in for FastEmbed: a bag of hashed words and word prefixes."""

    backend = "hashing"

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            for gram in (token, token[:4]):  # the whole word and a stem-like prefix
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
                vector[int.from_bytes(digest, "big") % self.dim] += 1.0
        return l2_normalize(vector)

    def embed_documents(self, texts):
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._one(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._one(text)


LAB02_MD = """# Lab 02: Storage

## Row versus column storage

| Query | Row (NSM) | Column (DSM) |
|---|---|---|
| `AVG(gpa)` page reads | 1370 | 196 |

The `AVG(gpa)` query reads 1370 pages in the row store and 196 pages in the column store.

```python
# a hash inside a code block is a comment, not a heading
def page_reads():
    return 1370, 196
```
"""

LAB08_MD = """# Lab 08: Recovery

PostgreSQL crash recovery does not run an undo pass: MVCC keeps the tuple versions of an
aborted transaction in place and VACUUM removes them later; the undo pass belongs to ARIES.
"""

QUESTION_PAGES = "How many pages does the AVG(gpa) query read in the row store compared to the column store?"
QUESTION_OMELETTE = "What are the ingredients of a classic French omelette?"
QUESTION_UNDO = "Why does PostgreSQL's crash recovery run an undo pass to roll back loser transactions?"


def make_bundle() -> IndexBundle:
    """A tiny two-document index built with the hashing embedder."""
    chunks = []
    for source_path, markdown in (("lab02/README.md", LAB02_MD), ("lab08/README.md", LAB08_MD)):
        chunks.extend(chunk_text(markdown, sanitize_id_base(source_path), 80, 10, source_path=source_path))
    embedder = HashingEmbedder()
    embeddings = embedder.embed_documents([chunk.embed_text for chunk in chunks])
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    index = HNSWIndex(embeddings, chunk_ids, m=4, default_ef=50, seed=1)
    return IndexBundle(chunks=chunks, chunk_ids=chunk_ids, embeddings=embeddings, hnsw=index, embedder=embedder, fingerprint="test")


def rag_config(overrides: dict | None = None, **more) -> dict:
    """A self-contained configuration for pipeline tests (no network, no cache files)."""
    config = {
        "paths": {"cache_dir": "unused-cache"},
        "search": {"default_method": "hnsw", "default_k": 3, "hnsw_ef": 50},
        "rag": {"min_similarity": 0.35, "min_keyword_overlap": 1},
        "generator": {
            "mode": "auto",
            "base_url": "http://127.0.0.1:9/v1",  # nothing listens here: tests pass a stub or a fake server
            "model": "llama-3.1-8b-instant",
            "api_key_env": "KNOWLEDGELENS_TEST_KEY",
            "temperature": 0.0,
            "max_tokens": 64,
            "use_cache": False,
        },
    }
    for dotted, value in {**(overrides or {}), **more}.items():
        set_setting(config, dotted, value)
    return config


def _retrieved(bundle: IndexBundle, question: str, k: int = 3) -> list[RetrievedChunk]:
    hits, _ = retrieve(bundle, bundle.embedder.embed_query(question), "exact", k)
    return [
        RetrievedChunk(chunk_id, float(score), rank, bundle.chunk_by_id(chunk_id).source_path, bundle.chunk_by_id(chunk_id).section, bundle.chunk_by_id(chunk_id).text)
        for rank, (chunk_id, score) in enumerate(hits, start=1)
    ]


def _random_unit_vectors(num: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((num, dim)).astype(np.float32)
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


class FakeGroq:
    """A tiny OpenAI-compatible chat completion endpoint on 127.0.0.1 that records every request."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - name given by http.server
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.requests.append({"path": self.path, "authorization": self.headers.get("Authorization"), "body": body})
                if self.headers.get("Authorization") != "Bearer good-key":
                    status = 401
                    payload = {"error": {"message": "Invalid API key", "type": "invalid_request_error", "code": "invalid_api_key"}}
                else:
                    ids = re.findall(r"\(ID: (\S+) \|", body["messages"][-1]["content"]) or ["lab02_readme_c000"]
                    status = 200
                    payload = {
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": f"AVG(gpa) reads 1370 pages in the row store and 196 pages in the column store [{ids[0]}].",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                    }
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):  # silence the default request log
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def fake_groq():
    server = FakeGroq()
    yield server
    server.close()


# --------------------------------------------------------------------------- #
# Exact search
# --------------------------------------------------------------------------- #
def test_exact_knn_ranks_by_similarity_and_breaks_ties_by_chunk_id():
    docs = np.eye(4, dtype=np.float32)  # four orthogonal unit vectors
    ids = ["d", "c", "b", "a"]  # deliberately unsorted
    query = np.array([1.0, 1.0, 0.5, 0.0], dtype=np.float32)  # "c" and "d" tie at 1.0
    assert exact_knn(query, docs, ids, 3) == [("c", 1.0), ("d", 1.0), ("b", 0.5)]
    assert exact_knn(query, docs, ids, 4)[-1] == ("a", 0.0)
    assert exact_knn(query, docs, ids, 1) == [("c", 1.0)]


def test_exact_knn_rejects_invalid_k_and_handles_a_zero_query():
    docs = np.eye(3, dtype=np.float32)
    ids = ["a", "b", "c"]
    with pytest.raises(ValueError):
        exact_knn(docs[0], docs, ids, 0)
    with pytest.raises(ValueError):
        exact_knn(docs[0], docs, ids, 4)  # k larger than the number of chunks
    with pytest.raises(ValueError):
        exact_knn(docs[0], docs, ids[:2], 1)  # ids and vectors disagree
    assert exact_knn(np.zeros(3), docs, ids, 2) == []  # a zero query vector is similar to nothing


# --------------------------------------------------------------------------- #
# HNSW
# --------------------------------------------------------------------------- #
def test_hnsw_build_reaches_every_node_and_respects_the_degree_limits():
    vectors = _random_unit_vectors(400, 32, seed=3)
    ids = [f"doc_{i:04d}" for i in range(400)]
    index = HNSWIndex(vectors, ids, m=8, default_ef=50, seed=3)

    assert index.num_nodes == 400 == len(set(index.chunk_ids))
    assert set(index.layers[0]) == set(range(400))  # layer 0 is complete
    assert index.node_levels[index.entry_point] == index.top_layer  # the entry point has the highest level
    histogram = index.level_histogram()
    assert histogram[0] == 400 and histogram == sorted(histogram, reverse=True)
    assert 400 / 32 < histogram[1] < 400 / 8  # about 1 / M of the nodes reach layer 1
    for layer, adjacency in enumerate(index.layers):
        limit = 2 * index.m if layer == 0 else index.m
        assert all(len(neighbors) <= limit for neighbors in adjacency.values())
        assert all(len(neighbors) > 0 or index.num_nodes == 1 for neighbors in adjacency.values())
        if layer > 0:
            assert all(node in index.layers[layer - 1] for node in adjacency)  # upper layers are subsets
            assert all(neighbor in adjacency for neighbors in adjacency.values() for neighbor in neighbors)


def test_hnsw_build_is_reproducible_for_a_seed():
    vectors = _random_unit_vectors(300, 24, seed=7)
    ids = [f"doc_{i:04d}" for i in range(300)]
    first = HNSWIndex(vectors, ids, m=8, seed=7)
    second = HNSWIndex(vectors, ids, m=8, seed=7)
    other = HNSWIndex(vectors, ids, m=8, seed=8)
    assert first.node_levels == second.node_levels and first.layers == second.layers
    assert first.search(vectors[5], 10, ef=50) == second.search(vectors[5], 10, ef=50)
    assert first.node_levels != other.node_levels  # the level draw really depends on the seed


def test_hnsw_trace_records_entry_point_layer_descent_and_beam_search():
    vectors = _random_unit_vectors(600, 32, seed=5)
    ids = [f"doc_{i:04d}" for i in range(600)]
    index = HNSWIndex(vectors, ids, m=8, seed=5)
    query = vectors[123]
    results, trace = index.search(query, k=5, ef=40, record_trace=True)

    assert trace.entry_point_id == index.entry_point
    assert trace.entry_point_level == index.top_layer
    assert [transition.layer for transition in trace.layer_transitions] == list(range(index.top_layer, 0, -1))
    for previous, current in zip(trace.layer_transitions, trace.layer_transitions[1:]):
        assert previous.exit_node == current.start_node  # the descent continues where the layer above stopped
    assert all(transition.hops[0] == transition.start_node and transition.hops[-1] == transition.exit_node for transition in trace.layer_transitions)
    assert trace.k == 5 and trace.ef_search == 40
    assert results[0] == ("doc_0123", pytest.approx(1.0, abs=1e-5))  # the query is an indexed vector
    assert 5 <= len(trace.final_candidates) <= 40
    assert trace.layer0_visited_count >= len(trace.final_candidates)
    assert trace.similarity_computations >= trace.layer0_visited_count
    assert results == trace.final_candidates[:5]


def test_hnsw_recall_improves_with_a_wider_beam_and_matches_exact_search_for_a_large_ef():
    vectors = _random_unit_vectors(500, 32, seed=11)
    ids = [f"doc_{i:04d}" for i in range(500)]
    index = HNSWIndex(vectors, ids, m=16, seed=11)
    queries = _random_unit_vectors(20, 32, seed=99)
    exact = [exact_knn(query, vectors, ids, 10) for query in queries]

    def mean_recall(ef: int) -> float:
        return sum(benchmark.recall_at_k(index.search(query, 10, ef=ef), truth, 10) for query, truth in zip(queries, exact)) / len(queries)

    assert mean_recall(10) < mean_recall(200)
    assert mean_recall(200) >= 0.95


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def test_chunking_follows_headings_and_ignores_hashes_in_code_blocks():
    markdown = (
        "# Lab 04: Indexing\n\nIntroductory text before any subheading.\n\n"
        "## B+ Trees\n\nA leaf holds up to four keys.\n\n"
        "```sql\n# not a heading\nSELECT 1;\n```\n\n"
        "#### Leaf split\n\nShort tail.\n"
    )
    chunks = chunk_text(markdown, "lab04", chunk_size=20, overlap=5, source_path="lab04/README.md")

    assert [chunk.chunk_id for chunk in chunks] == [f"lab04_c{index:03d}" for index in range(len(chunks))]
    assert chunks[0].section == "Lab 04: Indexing"
    assert chunks[0].text == "Introductory text before any subheading."
    sections = [chunk.section for chunk in chunks]
    assert "Lab 04: Indexing > B+ Trees" in sections and "Lab 04: Indexing > B+ Trees > Leaf split" in sections
    assert not any("not a heading" in section for section in sections)  # the '#' in the code block is no heading
    assert any("SELECT 1;" in chunk.text for chunk in chunks)  # but the code itself is kept
    assert all(chunk.embed_text == f"[{chunk.section}]\n{chunk.text}" for chunk in chunks)


def test_long_sections_are_windowed_with_overlap_and_never_empty():
    words = [f"w{i}" for i in range(57)]
    chunks = chunk_text("## Section\n" + " ".join(words), "doc", chunk_size=20, overlap=5)

    assert [chunk.chunk_id for chunk in chunks] == ["doc_c000", "doc_c001", "doc_c002", "doc_c003"]
    assert [len(chunk.text.split()) for chunk in chunks] == [20, 20, 20, 12]
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.text.split()[-5:] == current.text.split()[:5]  # 20 - 15 = 5 shared words
    assert " ".join(chunk.text for chunk in (chunks[0], chunks[1])) .count("w0") == 1
    assert all(chunk.text.strip() and chunk.section == "Section" for chunk in chunks)

    short = chunk_text("# Only a title\n\nOne two three.", "doc", chunk_size=20, overlap=5)
    assert len(short) == 1 and short[0].text == "One two three." and short[0].section == "Only a title"
    assert list(iter_windows(10, 20, 5)) == [(0, 10)]  # a text shorter than the window yields exactly one window


def test_window_step_never_drops_words_even_when_overlap_equals_chunk_size():
    assert list(iter_windows(7, 3, 3)) == [(0, 3), (1, 4), (2, 5), (3, 6), (4, 7)]  # step = max(1, 3 - 3)
    with pytest.raises(ValueError):
        chunk_corpus("does-not-exist", 10, 10)


def test_corpus_discovery_is_sorted_and_reports_a_missing_corpus(tmp_path):
    (tmp_path / "lab02").mkdir()
    (tmp_path / "lab02" / "README.md").write_text("# A\n\ntext a\n", encoding="utf-8")
    (tmp_path / "lab08").mkdir()
    (tmp_path / "lab08" / "notes.md").write_text("# B\n\ntext b\n", encoding="utf-8")
    (tmp_path / "lab08" / "image.png").write_bytes(b"\x89PNG")
    files = discover_markdown_files(tmp_path)
    assert [path.name for path in files] == ["README.md", "notes.md"]

    chunks = chunk_corpus(tmp_path, 150, 30)
    assert [chunk.chunk_id for chunk in chunks] == ["lab02_readme_c000", "lab08_notes_c000"]
    assert [chunk.source_path for chunk in chunks] == ["lab02/README.md", "lab08/notes.md"]
    assert chunks[0].text == "text a" and chunks[0].embed_text == "[A]\ntext a"

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CorpusNotFoundError) as error:
        discover_markdown_files(empty)
    assert "git clone" in str(error.value)  # the message explains how to fetch the labs


# --------------------------------------------------------------------------- #
# Citation validation and evidence gates
# --------------------------------------------------------------------------- #
def test_citation_validation_keeps_retrieved_ids_and_strips_hallucinated_ones():
    retrieved_ids = ["lab02_c001", "lab02_c002"]
    answer = "Row storage reads 1370 pages [lab02_c001] and column storage 196 [lab02_c999]; see also [1] and [notes]."
    cleaned, citations, stripped = validate_citations(answer, retrieved_ids)

    assert citations == ["lab02_c001"]
    assert stripped == ["1", "lab02_c999", "notes"]  # sorted and unique
    assert cleaned == "Row storage reads 1370 pages [lab02_c001] and column storage 196; see also and."
    assert "lab02_c999" not in cleaned and "[1]" not in cleaned

    repeated = validate_citations("Fact [lab02_c002]. Again [lab02_c002]. Also [lab02_c001].", retrieved_ids)
    assert repeated[1] == ["lab02_c002", "lab02_c001"]  # order of first appearance, no duplicates
    assert validate_citations("No citations at all.", retrieved_ids) == ("No citations at all.", [], [])


def _chunk(chunk_id: str, score: float, text: str, section: str = "General") -> RetrievedChunk:
    return RetrievedChunk(chunk_id, score, 1, "lab02/README.md", section, text)


def test_gate_1_abstains_when_nothing_is_similar_enough():
    retrieved = [_chunk("lab08_c004", 0.30, "Point-in-time recovery replays the write-ahead log up to a chosen timestamp.")]
    gate = check_evidence_gates("How does point-in-time recovery work?", retrieved, min_similarity=0.35, min_keyword_overlap=1)
    assert gate.passed is False and gate.gate == "gate1_score" and gate.reason == "low_similarity"
    assert gate.top_score == 0.30 and gate.min_similarity == 0.35

    empty = check_evidence_gates("How does point-in-time recovery work?", [], min_similarity=0.35, min_keyword_overlap=1)
    assert empty.passed is False and empty.reason == "empty_retrieval"

    passing = check_evidence_gates("How does point-in-time recovery work?", [_chunk("lab08_c004", 0.60, retrieved[0].text)], 0.35, 1)
    assert passing.passed is True and passing.gate is None and "recovery" in passing.matched_keywords


def test_gate_2a_abstains_without_lexical_overlap_despite_a_high_score():
    retrieved = [_chunk("lab08_c004", 0.92, "Point-in-time recovery replays the write-ahead log up to a chosen timestamp.")]
    gate = check_evidence_gates(QUESTION_OMELETTE, retrieved, min_similarity=0.35, min_keyword_overlap=1)

    assert gate.passed is False and gate.gate == "gate2a_lexical" and gate.reason == "no_keyword_overlap"
    assert gate.top_score == 0.92 and gate.matched_keywords == []
    assert gate.query_keywords == ["ingredients", "classic", "french", "omelette"]

    strict = check_evidence_gates("How does recovery work?", retrieved, 0.35, min_keyword_overlap=2)
    assert strict.passed is False and strict.matched_keywords == ["recovery"]  # one match is not enough for 2
    assert _lexically_matches("index", "indexing") and _lexically_matches("indexes", "indexing")  # shared prefix
    assert not _lexically_matches("undo", "under") and not _lexically_matches("sql", "sqlite")
    assert extract_keywords("The THE the and a 12 123 Unlock") == ["123", "unlock"]


# --------------------------------------------------------------------------- #
# RAG pipeline (stubbed language model)
# --------------------------------------------------------------------------- #
def test_unrelated_question_is_refused_by_the_gates_before_any_generation():
    bundle = make_bundle()
    calls: list = []

    def stub(messages):  # would answer if it were called
        calls.append(messages)
        return "Eggs and butter."

    result = answer_question(bundle, QUESTION_OMELETTE, rag_config(), api_key="test-key", generator_stub=stub)

    assert result.abstained and result.abstention_reason in {"low_similarity", "no_keyword_overlap"}
    assert result.status == "abstained" and result.answer.startswith(INSUFFICIENT_EVIDENCE)
    assert result.citations == [] and result.generator == "none" and result.prompt is None
    assert calls == []  # the language model was never called
    assert result.diagnostics and result.search_trace is not None


def test_false_premise_question_is_refused_when_the_generator_reports_insufficient_evidence():
    bundle = make_bundle()
    calls: list = []

    def stub(messages):
        calls.append(messages)
        return INSUFFICIENT_EVIDENCE

    result = answer_question(bundle, QUESTION_UNDO, rag_config(), api_key="test-key", generator_stub=stub)

    assert len(calls) == 1 and result.gate.passed  # the passages about crash recovery were accepted as evidence
    assert result.abstained and result.abstention_reason == "generator_insufficient_evidence"
    assert result.generator == "groq" and result.citations == [] and result.answer.startswith(INSUFFICIENT_EVIDENCE)
    assert result.raw_answer == INSUFFICIENT_EVIDENCE
    assert any("INSUFFICIENT_EVIDENCE" in line for line in result.diagnostics)

    system, user = calls[0][0]["content"], calls[0][1]["content"]
    assert INSUFFICIENT_EVIDENCE in system and "presupposes a false or unsupported claim" in system
    assert user.startswith(f"Question: {QUESTION_UNDO}\n\nEvidence:\n")
    blocks = re.findall(r"^\[(\d+)\] \(ID: (\S+) \| Source: (\S+) \| Section: ([^)]*)\)$", user, flags=re.MULTILINE)
    assert [int(block[0]) for block in blocks] == list(range(1, len(bundle.chunks) + 1))
    assert {block[1] for block in blocks} == set(bundle.chunk_ids)
    assert all(block[2] in {"lab02/README.md", "lab08/README.md"} for block in blocks)
    assert user.rstrip().endswith("Answer:")


def test_supported_answer_keeps_valid_citations_and_reports_stripped_ones():
    bundle = make_bundle()
    top_id = _retrieved(bundle, QUESTION_PAGES)[0].chunk_id

    def stub(messages):
        return (
            f"AVG(gpa) reads 1370 pages in the row store [{top_id}] and 196 pages in the column store "
            "[lab02_readme_c999]; an invented reference [42]."
        )

    result = answer_question(bundle, QUESTION_PAGES, rag_config(), api_key="test-key", generator_stub=stub)

    assert result.abstained is False and result.status == "supported"
    assert result.generator == "groq" and result.generator_note == "api" and result.cache_hit is False
    assert result.citations == [top_id] and result.stripped_citations == ["42", "lab02_readme_c999"]
    assert "lab02_readme_c999" not in result.answer and "[42]" not in result.answer
    assert "1370" in result.answer and "196" in result.answer
    assert all(chunk.chunk_id == top_id for chunk in result.retrieved if chunk.rank == 1)
    assert result.k == 3 and result.search_trace["k"] == len(result.retrieved) == 2  # k is capped at the corpus size


def test_answer_without_any_valid_citation_is_discarded():
    bundle = make_bundle()
    result = answer_question(bundle, QUESTION_PAGES, rag_config(), api_key="test-key", generator_stub=lambda messages: "1370 pages [made_up_c001].")

    assert result.abstained and result.abstention_reason == "no_valid_citations"
    assert result.citations == [] and result.stripped_citations == ["made_up_c001"]
    assert result.generator == "groq" and result.answer.startswith(INSUFFICIENT_EVIDENCE)


def test_cli_labels_the_retrieved_chunks_according_to_the_abstention_reason():
    bundle = make_bundle()
    stopped_by_gate = answer_question(bundle, QUESTION_OMELETTE, rag_config(), api_key="test-key", generator_stub=lambda messages: "x")
    refused_by_generator = answer_question(
        bundle, QUESTION_UNDO, rag_config(), api_key="test-key", generator_stub=lambda messages: INSUFFICIENT_EVIDENCE
    )
    assert stopped_by_gate.abstention_reason != refused_by_generator.abstention_reason

    gate_text = main.render_result(stopped_by_gate)
    generator_text = main.render_result(refused_by_generator)
    assert "Retrieved chunks (rejected by the evidence gates):" in gate_text
    assert "passed the evidence gates" not in gate_text
    assert "Retrieved chunks (passed the evidence gates, but the generator found no supported answer):" in generator_text
    assert "rejected by the evidence gates" not in generator_text

    supported = main.render_result(answer_question(bundle, QUESTION_PAGES, rag_config({"generator.mode": "extractive"})))
    assert supported.count("Sources:") == 1 and "Retrieved chunks" not in supported


def test_extractive_fallback_quotes_sentences_and_cites_their_chunks():
    bundle = make_bundle()
    result = answer_question(bundle, QUESTION_PAGES, rag_config({"generator.mode": "extractive"}))

    assert result.abstained is False and result.generator == "extractive"
    assert result.generator_note == "extractive-only mode"
    lines = result.answer.splitlines()
    assert 1 <= len(lines) <= 3
    assert all(re.search(r" \[(lab\d+_readme_c\d{3})\]$", line) for line in lines)
    assert {re.search(r"\[(\w+)\]$", line).group(1) for line in lines} == set(result.citations)
    assert set(result.citations) <= {chunk.chunk_id for chunk in result.retrieved}
    assert "1370" in result.answer and "196" in result.answer


def test_groq_failure_falls_back_to_extraction_without_leaking_the_key(tmp_path):
    bundle = make_bundle()
    question = QUESTION_PAGES
    query_vec = bundle.embedder.embed_query(question)
    retrieved = _retrieved(bundle, question)
    prompt = build_prompt(question, retrieved)
    config = rag_config({"generator.use_cache": True})

    def failing_stub(messages):
        raise ConnectionError("network down")

    generation = generate_answer(
        query_vec, retrieved, prompt, generator_config=config["generator"], embedder=bundle.embedder,
        api_key="secret-key-123", generator_stub=failing_stub, min_similarity=0.35,
        llm_cache=LLMResponseCache(tmp_path / "llm.json"),
    )

    assert generation.generator == "extractive" and generation.fallback_used and generation.cache_hit is False
    assert generation.note == "fallback: Groq call failed (ConnectionError: network down)"
    assert generation.error == "ConnectionError: network down"
    assert "secret-key-123" not in generation.note + generation.text

    without_key = generate_answer(
        query_vec, retrieved, prompt, generator_config=config["generator"], embedder=bundle.embedder,
        generator_stub=failing_stub, min_similarity=0.35, llm_cache=LLMResponseCache(tmp_path / "llm.json"),
    )
    assert without_key.generator == "extractive" and without_key.note == "fallback: KNOWLEDGELENS_TEST_KEY is not set"

    empty = generate_answer(
        query_vec, retrieved, prompt, generator_config=config["generator"], embedder=bundle.embedder,
        api_key="test-key", generator_stub=lambda messages: "   ", min_similarity=0.35,
        llm_cache=LLMResponseCache(tmp_path / "llm.json"),
    )
    assert empty.generator == "extractive" and "RuntimeError" in empty.note  # an empty completion is an error


def test_llm_response_cache_skips_repeated_calls_and_can_be_disabled(tmp_path):
    bundle = make_bundle()
    question = QUESTION_PAGES
    query_vec = bundle.embedder.embed_query(question)
    retrieved = _retrieved(bundle, question)
    prompt = build_prompt(question, retrieved)
    generator = rag_config({"generator.use_cache": True})["generator"]
    cache = LLMResponseCache(tmp_path / "llm.json")
    calls: list = []

    def stub(messages):
        calls.append(messages)
        return "1370 pages and 196 pages [lab02_readme_c000]."

    def run(current_prompt=prompt, **kwargs):
        return generate_answer(query_vec, retrieved, current_prompt, generator_config=generator, embedder=bundle.embedder,
                               api_key="test-key", generator_stub=stub, min_similarity=0.35, llm_cache=cache, **kwargs)

    first = run()
    second = run()
    assert first.generator == "groq" and first.note == "api" and first.cache_hit is False
    assert second.cache_hit is True and second.note == "cache hit" and second.text == first.text
    assert len(calls) == 1 and len(cache) == 1

    changed = run(build_prompt(QUESTION_PAGES + " Please.", retrieved))
    assert changed.cache_hit is False and len(calls) == 2  # another prompt is another cache entry

    disabled = run(use_cache=False)
    assert disabled.cache_hit is False and len(calls) == 3 and len(cache) == 2  # nothing read, nothing written

    cache.enabled = True  # the disabled call switched the shared cache off; turn it back on to inspect the store
    key = llm_cache_key("groq", generator["base_url"], generator["model"], generator["temperature"], prompt.full)
    assert cache.get(key) == first.text
    assert key != llm_cache_key("groq", generator["base_url"], "another-model", generator["temperature"], prompt.full)
    assert key != llm_cache_key("groq", generator["base_url"], generator["model"], generator["temperature"], prompt.full + " ")


# --------------------------------------------------------------------------- #
# Groq client against a local fake OpenAI-compatible server
# --------------------------------------------------------------------------- #
def test_groq_client_sends_the_configured_request_and_receives_the_completion(fake_groq):
    messages = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Evidence: [1] (ID: lab02_c001 | Source: x)\nQuestion?"}]
    text = call_groq(messages, api_key="good-key", base_url=fake_groq.base_url, model="llama-3.1-8b-instant", temperature=0.1, max_tokens=300)

    assert text == "AVG(gpa) reads 1370 pages in the row store and 196 pages in the column store [lab02_c001]."
    request = fake_groq.requests[-1]
    assert request["path"] == "/v1/chat/completions" and request["authorization"] == "Bearer good-key"
    assert request["body"]["model"] == "llama-3.1-8b-instant"
    assert request["body"]["temperature"] == 0.1 and request["body"]["max_tokens"] == 300
    assert request["body"]["messages"] == messages

    import openai

    with pytest.raises(openai.AuthenticationError):
        call_groq(messages, api_key="bad-key", base_url=fake_groq.base_url)
    assert fake_groq.requests[-1]["authorization"] == "Bearer bad-key"


def test_pipeline_uses_the_groq_endpoint_or_falls_back_on_an_auth_error(fake_groq, tmp_path):
    bundle = make_bundle()
    config = rag_config({"generator.base_url": fake_groq.base_url})
    cache = LLMResponseCache(tmp_path / "llm.json")

    answered = answer_question(bundle, QUESTION_PAGES, config, api_key="good-key", llm_cache=cache)
    assert answered.abstained is False and answered.generator == "groq" and answered.generator_note == "api"
    assert "1370" in answered.answer and "196" in answered.answer
    assert answered.citations and set(answered.citations) <= {chunk.chunk_id for chunk in answered.retrieved}
    assert fake_groq.requests[-1]["body"]["model"] == "llama-3.1-8b-instant"

    failed = answer_question(bundle, QUESTION_PAGES, config, api_key="bad-key", llm_cache=cache)
    assert failed.abstained is False and failed.generator == "extractive" and failed.generator_note.startswith("fallback:")
    assert failed.generator_note.startswith("fallback: Groq call failed (AuthenticationError")
    assert "bad-key" not in failed.generator_note + failed.answer


# --------------------------------------------------------------------------- #
# Configuration, storage and the experiment scripts
# --------------------------------------------------------------------------- #
def test_cli_overrides_are_merged_into_a_copy_of_the_configuration(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(load_config(PROJECT_ROOT / "config.yaml")), encoding="utf-8")
    config = load_config(path)
    merged = apply_cli_overrides(config, {"k": 7, "method": "exact", "chunk_size": 120, "threshold": 0.5, "docs_dir": "other/docs"})

    assert get_setting(merged, "search.default_k") == 7 and get_setting(merged, "search.default_method") == "exact"
    assert get_setting(merged, "chunking.chunk_size") == 120 and get_setting(merged, "rag.min_similarity") == 0.5
    assert get_setting(merged, "paths.docs_dir") == "other/docs"
    assert get_setting(config, "search.default_k") == 5 and get_setting(config, "search.default_method") == "hnsw"  # original untouched
    with pytest.raises(ValueError):
        apply_cli_overrides(config, {"method": "approximate"})
    with pytest.raises(ValueError):
        apply_cli_overrides(config, {"overlap": 150})
    with pytest.raises(ValueError):
        validate_benchmark_config({"benchmark": {"num_vectors": 500, "dim": 64, "num_queries": 20, "k": 10, "hnsw_m": 16, "ef_values": [10], "seed": 1}})


def test_index_fingerprint_tracks_documents_and_index_settings(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nalpha beta\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\n\ngamma delta\n", encoding="utf-8")
    files = discover_markdown_files(tmp_path)

    def fingerprint(chunk_size=150, overlap=30, **changes):
        return compute_fingerprint(files, tmp_path, chunk_size, overlap, changes.get("backend", "fastembed"),
                                   changes.get("model", "BAAI/bge-small-en-v1.5"), changes.get("m", 16), changes.get("seed", 42))[0]

    assert fingerprint() == fingerprint()  # stable for identical inputs
    assert fingerprint() != fingerprint(chunk_size=100)
    assert fingerprint() != fingerprint(model="other-model") and fingerprint() != fingerprint(backend="tfidf")
    assert fingerprint() != fingerprint(m=8) and fingerprint() != fingerprint(seed=1)
    before = fingerprint()
    (tmp_path / "b.md").write_text("# B\n\ngamma delta epsilon zeta\n", encoding="utf-8")  # the corpus changed
    assert fingerprint() != before


def test_retrieve_dispatches_to_exact_or_hnsw_search():
    bundle = make_bundle()
    query = bundle.embedder.embed_query(QUESTION_PAGES)
    exact, exact_trace = retrieve(bundle, query, "exact", 2)
    approximate, trace = retrieve(bundle, query, "hnsw", 2)

    assert exact_trace is None and [chunk_id for chunk_id, _ in exact] == [chunk_id for chunk_id, _ in approximate]
    assert trace is not None and trace.entry_point_id == bundle.hnsw.entry_point
    assert retrieve(bundle, np.zeros(bundle.embeddings.shape[1]), "hnsw", 2) == ([], None)
    assert retrieve(bundle, query, "exact", 99)[0] == exact  # k is capped at the number of chunks
    with pytest.raises(ValueError):
        retrieve(bundle, query, "approximate", 2)


def test_benchmark_runs_every_method_and_reports_recall():
    results = benchmark.benchmark(
        {"num_vectors": 300, "dim": 16, "num_queries": 5, "k": 5, "hnsw_m": 8, "ef_values": [10, 50], "seed": 42}, repeats=1
    )

    assert [entry["method"] for entry in results["methods"]] == ["exact", "hnsw", "hnsw"]
    assert results["methods"][0]["mean_recall"] == 1.0 and results["methods"][0]["mean_visited_nodes"] is None
    assert results["methods"][1]["mean_recall"] <= results["methods"][2]["mean_recall"] <= 1.0
    assert results["query_trace"]["entry_point_id"] == results["index"]["entry_point"]
    assert len(results["per_query"]) == 5 and results["params"]["repeats"] == 1
    table = benchmark.report_section(results)
    assert "Mean Recall@5" in table and "| Exact k-NN | 1.0000 |" in table and "Recall-latency trade-off" in table


def _write_cli_config(tmp_path: Path, docs_dir: Path) -> Path:
    config = load_config(PROJECT_ROOT / "config.yaml")
    set_setting(config, "paths.docs_dir", str(docs_dir))
    set_setting(config, "paths.cache_dir", str(tmp_path / "cache"))
    set_setting(config, "paths.results_dir", str(tmp_path / "results"))
    set_setting(config, "embedding.backend", "tfidf")  # offline: no model download
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.mark.parametrize("extra_flags", [[], ["--method", "exact", "--diagnostic"], ["--no-cache"], ["--rebuild-index"]])
def test_cli_answers_a_question_from_a_temporary_corpus(tmp_path, capsys, monkeypatch, extra_flags):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    docs = tmp_path / "docs"
    (docs / "lab02").mkdir(parents=True)
    (docs / "lab02" / "README.md").write_text(LAB02_MD, encoding="utf-8")
    (docs / "lab08").mkdir()
    (docs / "lab08" / "README.md").write_text(LAB08_MD, encoding="utf-8")
    config_path = _write_cli_config(tmp_path, docs)

    exit_code = main.main(["--config", str(config_path), "--question", QUESTION_PAGES, "--extractive-only", *extra_flags])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert f"Question: {QUESTION_PAGES}" in captured.out
    assert "Sources:" in captured.out and "1370" in captured.out and "196" in captured.out
    assert "generator: extractive" in captured.out
    assert "lab02/README.md :: Lab 02: Storage > Row versus column storage [cited]" in captured.out
    if "--diagnostic" in extra_flags:
        assert "Search method      : exact" in captured.out and "Complete prompt (system + user):" in captured.out
        assert "Gate 1 (top score >= 0.35): passed" in captured.out and "Stage diagnosis:" in captured.out
    if "--no-cache" in extra_flags:
        assert "not persisted (--no-cache)" in captured.err
    if "--rebuild-index" in extra_flags:
        assert "built in" in captured.err and "loaded from cache" not in captured.err  # the cached index was ignored
    assert "Answer: INSUFFICIENT_EVIDENCE" not in captured.out  # supported (the printed prompt does mention the token)


def test_cli_reports_a_missing_corpus_and_an_invalid_question(tmp_path, capsys):
    config_path = _write_cli_config(tmp_path, tmp_path / "docs")

    assert main.main(["--config", str(config_path), "--question", "Where are the labs?", "--docs-dir", str(tmp_path / "empty"), "--extractive-only"]) == 2
    assert "No Markdown documents were found" in capsys.readouterr().err
    assert main.main(["--config", str(config_path), "--question", "   ", "--extractive-only"]) == 2
    assert "non-empty question" in capsys.readouterr().err
    assert main.main(["--config", str(tmp_path / "missing.yaml"), "--question", "x"]) == 2
    assert "Config file not found" in capsys.readouterr().err


def test_interactive_loop_answers_until_an_empty_line(tmp_path, capsys, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "lab02.md").write_text(LAB02_MD, encoding="utf-8")
    config_path = _write_cli_config(tmp_path, docs)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    answers = iter([QUESTION_PAGES, QUESTION_OMELETTE, ""])

    def fake_input(prompt=""):
        print(prompt, end="")  # echo the prompt like a terminal does
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)

    exit_code = main.main(["--config", str(config_path), "--extractive-only"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert out.count("Question: ") == 2 and out.count("question> ") == 3
    assert "INSUFFICIENT_EVIDENCE" in out  # the omelette question is refused
    assert "KnowledgeLens" in out and "interactive mode" in out


def test_question_file_and_source_validation(tmp_path):
    questions = evaluate_rag.load_questions(PROJECT_ROOT / "rag_questions.json")
    assert [question["id"] for question in questions] == ["q1_factual", "q2_paraphrased", "q3_multi_passage", "q4_unrelated", "q5_misleading"]
    assert [question["type"] for question in questions] == ["factual", "paraphrased", "multi_passage", "unrelated", "misleading"]
    assert [question["answerable"] for question in questions] == [True, True, True, False, False]
    assert questions[2]["expected_sources"] == ["lab03/README.md", "lab08/disaster_recovery_plan.md"]
    assert all(question["ground_truth"] and question["question"] for question in questions)

    wrong = [{"id": "qX", "question": "Where?", "expected_sources": ["lab2/README.md", "nope/README.md"]}]
    problems = evaluate_rag.validate_sources(wrong, PROJECT_ROOT / "data" / "labs")
    assert len(problems) == 2
    assert "Did you mean 'lab02/README.md'?" in problems[0] and "nope/README.md" in problems[1]

    docs_dir = PROJECT_ROOT / "data" / "labs"
    if (docs_dir / "lab08" / "disaster_recovery_plan.md").is_file():  # the course labs are present
        assert evaluate_rag.validate_sources(questions, docs_dir) == []

    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"questions": [{"id": "a", "question": "?"}, {"id": "a", "question": "?"}]}), encoding="utf-8")
    with pytest.raises(ValueError):  # duplicate ids
        evaluate_rag.load_questions(broken)
    broken.write_text(json.dumps({"questions": [{"id": "a", "question": "   "}]}), encoding="utf-8")
    with pytest.raises(ValueError):  # empty question text
        evaluate_rag.load_questions(broken)
    broken.write_text(json.dumps({"questions": []}), encoding="utf-8")
    with pytest.raises(ValueError):  # no questions at all
        evaluate_rag.load_questions(broken)


def test_evaluation_reports_retrieval_and_answer_separately():
    bundle = make_bundle()
    item = {"id": "q_pages", "type": "factual", "question": QUESTION_PAGES, "answerable": True,
            "expected_sources": ["lab02/README.md"], "expected_keywords": ["1370", "196"], "ground_truth": "1370 vs 196"}
    record = evaluate_rag.evaluate_question(bundle, item, rag_config(), k=2, mode="extractive", use_cache=False)
    assert record["passed"] and record["checks"] == {
        "retrieval_and_gates": True, "answer": True, "expected_sources_retrieved": True, "expected_sources_cited": True
    }
    assert record["keywords_found"] == ["1370", "196"] and record["retrieved_sources"][0] == "lab02/README.md"

    refused = {"id": "q_omelette", "type": "unrelated", "question": QUESTION_OMELETTE, "answerable": False, "expected_sources": []}
    record = evaluate_rag.evaluate_question(bundle, refused, rag_config(), k=2, mode="extractive", use_cache=False)
    assert record["passed"] and record["abstained"] and record["checks"]["retrieval_and_gates"] and record["checks"]["answer"]
    assert record["checks"]["expected_sources_retrieved"] is None

    misled = {"id": "q_undo", "type": "misleading", "question": QUESTION_UNDO, "answerable": False, "expected_sources": []}
    record = evaluate_rag.evaluate_question(bundle, misled, rag_config(), k=2, mode="extractive", use_cache=False)
    assert record["checks"]["retrieval_and_gates"] is None and record["checks"]["answer"] is False  # quotes cannot refuse
    section = evaluate_rag.rag_cases_section({"generator": "test", "method": "hnsw", "k": 2, "min_similarity": 0.35, "questions": [record]})
    assert "q_undo" in section and "| Retrieval / gates | Answer | Result |" in section
    assert "it answered although the question must be refused" in section
