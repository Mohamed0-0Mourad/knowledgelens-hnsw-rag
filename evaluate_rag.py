#!/usr/bin/env python3
"""Evaluate the RAG pipeline on the questions of ``rag_questions.json``.

For every question the script records the retrieved chunks and their cosine
scores, the answer, the validated citations and whether the pipeline answered
or abstained.  It then runs two ablations on the configured question (default
``q1_factual``) with the embedder and the search method held constant:

* ``k``: the same index searched with ``evaluation.ablation_k_values``;
* chunking: indexes rebuilt with each ``[chunk_size, overlap]`` pair of
  ``evaluation.ablation_chunk_configs``.

    python evaluate_rag.py --validate-sources     # check expected_sources only
    python evaluate_rag.py                        # full evaluation

Results are printed as Markdown tables, saved to ``results/rag_evaluation.json``
and written into the ``corpus``, ``search_methods``, ``rag_cases``, ``ablation_k``
and ``ablation_chunking`` sections of ``REPORT.md``.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from src.chunking import DEFAULT_SECTION, CorpusNotFoundError, discover_markdown_files
from src.config import apply_cli_overrides, get_setting, load_config, set_setting
from src.embeddings import ZERO_NORM_EPS
from src.exact_search import exact_knn
from src.rag import RAGResult, answer_question, describe_generator, describe_search_trace, split_sentences
from src.storage import IndexBundle, build_or_load_index, replace_report_section, render_markdown_table, save_json

REPORT_PATH = "REPORT.md"
RESULTS_FILE = "rag_evaluation.json"
SECTION_CORPUS = "corpus"
SECTION_SEARCH = "search_methods"
SECTION_CASES = "rag_cases"
SECTION_K = "ablation_k"
SECTION_CHUNKING = "ablation_chunking"
#: How many timed passes per method the search comparison on the course index runs.
TIMING_REPEATS = 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the KnowledgeLens RAG pipeline on rag_questions.json.")
    parser.add_argument("--config", default="config.yaml", help="path to the YAML configuration file (default: config.yaml)")
    parser.add_argument("--questions", help="path to the question file (default: paths.questions_file)")
    parser.add_argument("--docs-dir", dest="docs_dir", help="folder with the course Markdown files [paths.docs_dir]")
    parser.add_argument("--method", choices=("exact", "hnsw"), help="search method [search.default_method]")
    parser.add_argument("--k", type=int, help="default number of retrieved chunks [search.default_k]")
    parser.add_argument(
        "--validate-sources",
        dest="validate_sources",
        action="store_true",
        help="only check that every expected_sources entry exists under the docs folder",
    )
    parser.add_argument("--extractive-only", dest="extractive_only", action="store_true", help="skip the LLM")
    parser.add_argument("--no-cache", dest="no_cache", action="store_true", help="do not read or write any cache")
    parser.add_argument("--output", help="JSON output path (default: <results_dir>/rag_evaluation.json)")
    parser.add_argument("--no-report", dest="no_report", action="store_true", help="do not update REPORT.md")
    return parser


# --------------------------------------------------------------------------- #
# Question file
# --------------------------------------------------------------------------- #
def load_questions(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"{path} must contain a non-empty list of questions.")
    ids = [question.get("id") for question in questions]
    if any(not question_id for question_id in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Every question in {path} needs a unique, non-empty 'id' (got {ids}).")
    for question in questions:
        if not str(question.get("question", "")).strip():
            raise ValueError(f"Question {question.get('id')!r} in {path} has no 'question' text.")
    return questions


def validate_sources(questions: Sequence[dict], docs_dir: Path) -> list[str]:
    """Return one problem message per expected source that does not exist under ``docs_dir``."""
    try:
        existing = {path.relative_to(docs_dir).as_posix() for path in discover_markdown_files(docs_dir)}
    except CorpusNotFoundError:
        existing = set()
    problems: list[str] = []
    for question in questions:
        for source in question.get("expected_sources", []):
            if source in existing:
                continue
            close = difflib.get_close_matches(source, sorted(existing), n=1, cutoff=0.5)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            problems.append(
                f"[{question.get('id')}] expected source '{source}' does not exist under {docs_dir}.{hint} "
                "Fix expected_sources in the question file."
            )
    return problems


# --------------------------------------------------------------------------- #
# Evaluation of one question
# --------------------------------------------------------------------------- #
def _unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _short(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _normalise(text: str) -> str:
    """Lower-case, drop bold markers and thousands separators so ``1,370`` still matches ``1370``."""
    return re.sub(r"(?<=\d),(?=\d)", "", text.replace("**", "")).lower()


def _extractive_ranks(bundle: IndexBundle, question: str, result: RAGResult, keywords: Sequence[str]) -> dict:
    """Where the sentences holding each expected keyword rank among the extractive candidates.

    The extractive generator quotes the sentences with the highest similarity to the
    question.  A keyword sentence with a low rank was part of the evidence and was
    not quoted, which separates a weak generator from a failed retrieval.
    """
    if result.generator != "extractive" or result.abstained:
        return {}
    query_vector = bundle.embedder.embed_query(question)
    tagged = [(chunk.chunk_id, sentence) for chunk in result.retrieved for sentence in split_sentences(chunk.text)]
    if not tagged or float(np.linalg.norm(query_vector)) < ZERO_NORM_EPS:
        return {}
    vectors = np.asarray(bundle.embedder.embed_documents([sentence for _, sentence in tagged]))
    scores = vectors @ np.asarray(query_vector, dtype=np.float32)
    order = sorted(range(len(tagged)), key=lambda i: (-float(scores[i]), tagged[i][1]))
    ranks: dict[str, dict] = {}
    for keyword in keywords:
        for position, index in enumerate(order, 1):
            if _normalise(keyword) in _normalise(tagged[index][1]):
                ranks[keyword] = {
                    "chunk_id": tagged[index][0],
                    "rank": position,
                    "candidates": len(tagged),
                    "score": round(float(scores[index]), 4),
                }
                break
    return ranks


def evaluate_question(bundle: IndexBundle, item: dict, config: dict, *, k: int | None, mode: str | None, use_cache: bool) -> dict:
    """Run one question through the pipeline and compare the outcome with the expectations."""
    result = answer_question(bundle, item["question"], config, k=k, mode=mode, use_cache=use_cache)
    retrieved_sources = _unique([chunk.source_path for chunk in result.retrieved])
    cited_sources = _unique([bundle.chunk_by_id(chunk_id).source_path for chunk_id in result.citations])
    expected_sources = list(item.get("expected_sources", []))
    keywords = list(item.get("expected_keywords", []))
    answerable = bool(item.get("answerable", True))
    answer_lower = _normalise(result.answer)
    keywords_found = [keyword for keyword in keywords if _normalise(keyword) in answer_lower]
    # Where each expected keyword occurs in the retrieved evidence.  A keyword that
    # is in a retrieved chunk but not in the answer was dropped by the generator,
    # one that is in no retrieved chunk was never found by the search.
    keywords_in_evidence = {
        keyword: [chunk.chunk_id for chunk in result.retrieved if _normalise(keyword) in _normalise(chunk.text)]
        for keyword in keywords
    }

    # Two independent judgements: did retrieval (and the gates) do their part, and
    # is the final answer right?  Retrieval cannot see a false premise, so for a
    # misleading question only the generator can produce the expected abstention.
    if answerable:
        retrieval_check = all(source in retrieved_sources for source in expected_sources) if expected_sources else None
    elif item.get("type") == "misleading":
        retrieval_check = None
    else:
        retrieval_check = result.abstained and result.generator == "none"  # stopped by a gate
    if answerable:
        answer_check = not result.abstained and len(keywords_found) == len(keywords)
    else:
        answer_check = result.abstained
    checks = {
        "retrieval_and_gates": retrieval_check,
        "answer": answer_check,
        "expected_sources_retrieved": all(source in retrieved_sources for source in expected_sources) if expected_sources else None,
        "expected_sources_cited": all(source in cited_sources for source in expected_sources) if expected_sources else None,
    }
    return {
        "id": item["id"],
        "type": item.get("type", ""),
        "question": item["question"],
        "answerable": answerable,
        "expected_sources": expected_sources,
        "expected_keywords": keywords,
        "ground_truth": item.get("ground_truth", ""),
        **result.to_dict(),
        "retrieved_sources": retrieved_sources,
        "cited_sources": cited_sources,
        "keywords_found": keywords_found,
        "keywords_in_evidence": keywords_in_evidence,
        "extractive_keyword_ranks": _extractive_ranks(bundle, item["question"], result, keywords),
        "checks": checks,
        "passed": all(value for value in checks.values() if value is not None),
    }


def _status(run: dict) -> str:
    return f"abstained ({run['abstention_reason']})" if run["abstained"] else "supported"


def _yes_no(value: bool | None) -> str:
    return "n/a" if value is None else ("yes" if value else "no")


def corpus_section(bundle: IndexBundle, config: dict, log: str) -> str:
    lengths = [len(chunk.text.split()) for chunk in bundle.chunks]
    sources = _unique([chunk.source_path for chunk in bundle.chunks])
    sections = {(chunk.source_path, chunk.section) for chunk in bundle.chunks}
    histogram = list(reversed(bundle.hnsw.level_histogram()))
    return (
        f"**Chunking ({bundle.chunk_size} words, overlap {bundle.overlap}).** {log} The {len(sources)} Markdown files "
        f"are split into {len(sections)} heading-delimited sections, which become {bundle.num_chunks} chunks "
        f"({min(lengths)}-{max(lengths)} words, mean {sum(lengths) / len(lengths):.0f}). Every chunk is embedded with "
        f"`{get_setting(config, 'embedding.model_name', 'BAAI/bge-small-en-v1.5')}` into a "
        f"{bundle.embeddings.shape[1]}-dimensional unit vector, and the HNSW index (M = {bundle.hnsw.m}) built over them "
        f"has {len(histogram)} layers holding {', '.join(str(count) for count in histogram)} nodes from the top layer "
        f"down to layer 0."
    )


def search_agreement(bundle: IndexBundle, config: dict, questions: Sequence[dict]) -> dict:
    """Compare HNSW with exact search on real queries: the evaluation questions and every section heading."""
    k = int(get_setting(config, "search.default_k", 5))
    ef_values = [int(value) for value in get_setting(config, "benchmark.ef_values", [10, 50])]
    headings = _unique([chunk.section for chunk in bundle.chunks if chunk.section != DEFAULT_SECTION])
    texts = [item["question"] for item in questions] + headings
    started = time.perf_counter()
    vectors = bundle.embedder.embed_documents(texts)
    embed_ms = (time.perf_counter() - started) * 1000.0 / len(texts)

    def median_pass_ms(run) -> float:
        """Median over TIMING_REPEATS passes of the mean time per query of one pass."""
        samples = []
        for _ in range(TIMING_REPEATS):
            started = time.perf_counter()
            run()
            samples.append((time.perf_counter() - started) * 1000.0 / len(texts))
        return float(statistics.median(samples))

    exact_ms = median_pass_ms(lambda: [exact_knn(vector, bundle.embeddings, bundle.chunk_ids, k) for vector in vectors])
    exact = [exact_knn(vector, bundle.embeddings, bundle.chunk_ids, k) for vector in vectors]
    methods = []
    for ef in ef_values:
        query_ms = median_pass_ms(lambda ef=ef: [bundle.hnsw.search(vector, k, ef=ef) for vector in vectors])
        recalls: list[float] = []
        same_top1 = 0
        visited: list[int] = []
        for vector, truth in zip(vectors, exact):
            hits, trace = bundle.hnsw.search(vector, k, ef=ef, record_trace=True)
            truth_ids = {chunk_id for chunk_id, _ in truth}
            recalls.append(sum(1 for chunk_id, _ in hits if chunk_id in truth_ids) / k)
            same_top1 += int(bool(hits) and hits[0][0] == truth[0][0])
            visited.append(trace.layer0_visited_count)
        methods.append(
            {
                "method": "hnsw",
                "ef": ef,
                "mean_recall": sum(recalls) / len(recalls),
                "perfect_queries": sum(1 for value in recalls if value == 1.0),
                "top1_agreement": same_top1 / len(recalls),
                "mean_visited_nodes": sum(visited) / len(visited),
                "mean_query_ms": query_ms,
            }
        )
    return {
        "num_queries": len(texts),
        "num_questions": len(questions),
        "num_headings": len(headings),
        "num_nodes": bundle.num_chunks,
        "k": k,
        "mean_embed_ms": embed_ms,
        "exact_mean_query_ms": exact_ms,
        "timing_repeats": TIMING_REPEATS,
        "methods": methods,
    }


def search_methods_section(agreement: dict) -> str:
    total = agreement["num_queries"]
    rows = [
        [
            "Exact k-NN",
            "-",
            "1.0000",
            f"{total} of {total}",
            "1.00",
            str(agreement["num_nodes"]),
            f"{agreement['exact_mean_query_ms']:.3f}",
        ]
    ]
    rows += [
        [
            "HNSW",
            entry["ef"],
            f"{entry['mean_recall']:.4f}",
            f"{entry['perfect_queries']} of {total}",
            f"{entry['top1_agreement']:.2f}",
            f"{entry['mean_visited_nodes']:.1f}",
            f"{entry['mean_query_ms']:.3f}",
        ]
        for entry in agreement["methods"]
    ]
    table = render_markdown_table(
        [
            "Method",
            "Beam width ef",
            f"Mean Recall@{agreement['k']}",
            "Queries with full recall",
            "Top-1 identical to exact",
            "Mean visited nodes",
            "Mean query time (ms)",
        ],
        rows,
        align="left",
    )
    intro = (
        f"**HNSW versus exact search on the course index.** {total} real queries (the "
        f"{agreement['num_questions']} evaluation questions and {agreement['num_headings']} distinct section headings) "
        f"were searched with k = {agreement['k']} in the {agreement['num_nodes']}-node index; recall is measured "
        "against exact search over the same embeddings, and visited nodes are the nodes whose similarity a method "
        "computed (the exact scan computes all of them); every time is the median over "
        f"{agreement.get('timing_repeats', 1)} passes through all queries. Embedding a query took "
        f"{agreement['mean_embed_ms']:.0f} ms on average (queries embedded in batches), which is far more than either "
        "search method and is therefore left out of the comparison."
    )
    commentary = " ".join(
        f"With ef={entry['ef']} the beam visits {entry['mean_visited_nodes'] / agreement['num_nodes']:.1%} of the index "
        f"and returns the complete exact result for {entry['perfect_queries']} of {total} queries."
        for entry in agreement["methods"]
    )
    incomplete = [entry for entry in agreement["methods"] if entry["perfect_queries"] < total]
    if incomplete:
        commentary += (
            " A query that is incomplete at a small beam width has a true neighbour that the beam never reached: the "
            "simplified graph construction links every node to its nearest neighbours only and omits the diversity "
            "heuristic, so some true neighbours are hard to reach from the entry point on a limited budget."
        )
    complete = [entry for entry in agreement["methods"] if entry["perfect_queries"] == total]
    if complete:
        commentary += (
            f" With ef={complete[0]['ef']} the beam is wide enough to return the complete exact result for every query."
        )
    exact_ms = agreement["exact_mean_query_ms"]
    times = ", ".join(f"{entry['mean_query_ms']:.3f} ms" for entry in agreement["methods"])
    if all(exact_ms < entry["mean_query_ms"] for entry in agreement["methods"]):
        commentary += f" Exact search is faster than the HNSW beam at every beam width measured ({exact_ms:.3f} ms against {times})."
    elif any(exact_ms > entry["mean_query_ms"] for entry in agreement["methods"]):
        fastest = min(entry["mean_query_ms"] for entry in agreement["methods"])
        commentary += f" HNSW is faster than exact search at the widest beam width measured ({fastest:.3f} ms)."
    return f"{intro}\n\n{table}\n\n{commentary}"


def rag_cases_section(evaluation: dict) -> str:
    rows = []
    for run in evaluation["questions"]:
        expected = "abstain" if not run["answerable"] else "answer from " + ", ".join(run["expected_sources"])
        checks = run["checks"]
        rows.append(
            [
                run["id"],
                expected,
                f"{run['gate']['top_score']:.3f}",
                _status(run),
                run["generator"],
                _yes_no(checks["retrieval_and_gates"]),
                _yes_no(checks["answer"]),
                "pass" if run["passed"] else "FAIL",
            ]
        )
    table = render_markdown_table(
        [
            "Question",
            "Expected behaviour",
            "Top-1 cosine",
            "Observed status",
            "Generator",
            "Retrieval / gates",
            "Answer",
            "Result",
        ],
        rows,
        align="left",
    )
    questions = evaluation["questions"]
    retrieval_ok = sum(1 for run in questions if run["checks"]["retrieval_and_gates"])
    retrieval_applicable = sum(1 for run in questions if run["checks"]["retrieval_and_gates"] is not None)
    answer_ok = sum(1 for run in questions if run["checks"]["answer"])
    intro = (
        f"Generator: {evaluation['generator']}. Search method `{evaluation['method']}`, k = {evaluation['k']}, "
        f"minimum similarity {evaluation['min_similarity']}. Retrieval and the gates behaved as expected for "
        f"{retrieval_ok} of {retrieval_applicable} questions where they decide the outcome (a misleading question "
        f"reaches the generator by design), and the final answers matched the expectations for {answer_ok} of "
        f"{len(questions)}."
    )
    stopped = [
        f"`{run['id']}` was stopped by {run['gate']['gate']} (top-1 cosine {run['gate']['top_score']:.3f})"
        for run in questions
        if run["abstained"] and run["generator"] == "none"
    ]
    if stopped:
        intro += " " + "; ".join(stopped) + "."
    refused = [f"`{run['id']}`" for run in questions if run["abstained"] and run["generator"] != "none"]
    if refused:
        intro += " The generator itself reported insufficient evidence for " + ", ".join(refused) + "."
    failures = []
    dropped_by_extractor = False
    for run in questions:
        if run["checks"]["answer"]:
            continue
        if run["answerable"]:
            if run["abstained"]:
                why = "it abstained although the question is answerable"
            else:
                missing = [keyword for keyword in run["expected_keywords"] if keyword not in run["keywords_found"]]
                ranks = run.get("extractive_keyword_ranks") or {}
                parts = []
                for keyword in missing:
                    evidence = run.get("keywords_in_evidence", {}).get(keyword, [])
                    if keyword in ranks:
                        info = ranks[keyword]
                        parts.append(
                            f"{keyword} (its sentence in `{info['chunk_id']}` ranks {info['rank']} of "
                            f"{info['candidates']} by similarity to the question, cosine {info['score']:.3f})"
                        )
                    elif evidence:
                        parts.append(f"{keyword} (present in retrieved chunk {', '.join(evidence)})")
                    else:
                        parts.append(f"{keyword} (in no retrieved chunk)")
                why = "keyword(s) missing from the answer: " + "; ".join(parts)
                dropped_by_extractor = dropped_by_extractor or bool(ranks)
        else:
            why = "it answered although the question must be refused"
        failures.append(f"`{run['id']}` ({why})")
    if failures:
        intro += " The answer check failed for " + "; ".join(failures) + "."
    if dropped_by_extractor:
        intro += (
            " The extractive fallback quotes only the sentences that are most similar to the question, so the "
            "sentences holding these keywords were part of the evidence but were not quoted."
        )

    details: list[str] = []
    for run in questions:
        retrieved = ", ".join(
            f"`{chunk['source_path']}` ({chunk['score']:.3f})" for chunk in run["retrieved"]
        ) or "nothing"
        checks = run["checks"]
        details.append(f"**{run['id']}** - {run['question']}")
        details.append(f"- Retrieved: {retrieved}")
        details.append(f"- Answer: {_short(run['answer'], 600)}")
        if run["answerable"]:
            outcome = (
                f"keywords found {len(run['keywords_found'])} of {len(run['expected_keywords'])}"
                if not run["abstained"]
                else "abstained although the question is answerable"
            )
        else:
            outcome = "abstained as required" if run["abstained"] else "answered although the question must be refused"
        details.append(
            f"- Checks: retrieval and gates {_yes_no(checks['retrieval_and_gates'])}; answer {_yes_no(checks['answer'])} "
            f"({outcome}); expected sources retrieved {_yes_no(checks['expected_sources_retrieved'])}; expected sources "
            f"cited {_yes_no(checks['expected_sources_cited'])}."
        )
        details.append("")
    trace = evaluation["questions"][0].get("search_trace")
    if trace:
        details.append(f"Search trace of `{evaluation['questions'][0]['id']}` ({evaluation['method']}):")
        details.extend(describe_search_trace(trace, int(trace.get("num_nodes") or 0)))
    return "\n".join([intro, "", table, "", "### 5.1 Per-question results", "", "\n".join(details)]).rstrip()


def ablation_k_section(ablation: dict) -> str:
    rows = []
    for run in ablation["runs"]:
        rows.append(
            [
                run["k"],
                ", ".join(chunk["chunk_id"] for chunk in run["retrieved"]),
                f"{run['gate']['top_score']:.3f}",
                _status(run),
                _yes_no(run["checks"]["expected_sources_retrieved"]),
                f"{len(run['keywords_found'])}/{len(run['expected_keywords'])}",
                _short(run["answer"], 160),
            ]
        )
    table = render_markdown_table(
        ["k", "Retrieved chunks", "Top-1 cosine", "Status", "Expected source retrieved", "Keywords in answer", "Answer (excerpt)"],
        rows,
    )
    runs = sorted(ablation["runs"], key=lambda run: run["k"])
    top_ids = [run["retrieved"][0]["chunk_id"] if run["retrieved"] else None for run in runs]
    same_top = len(set(top_ids)) == 1
    outcomes = {(_status(run), len(run["keywords_found"]), len(run["expected_keywords"])) for run in runs}
    if len(outcomes) == 1:
        first = runs[0]
        outcome_text = (
            f"The outcome is the same for every value of k: the status is {_status(first)} and "
            f"{len(first['keywords_found'])} of {len(first['expected_keywords'])} expected keywords are in the answer."
        )
    else:
        outcome_text = " ".join(
            f"With k={run['k']} the status is {_status(run)} and "
            f"{len(run['keywords_found'])} of {len(run['expected_keywords'])} expected keywords are in the answer."
            for run in runs
        )
    commentary = [
        f"Both runs use the same index, embedder and `{ablation['method']}` search; only the number of retrieved "
        f"chunks differs. "
        + ("The top-ranked chunk is identical for both values of k. " if same_top else "The top-ranked chunk differs between the two values of k. ")
        + outcome_text
    ]
    smallest_ids = {chunk["chunk_id"] for chunk in runs[0]["retrieved"]}
    largest = [chunk for chunk in runs[-1]["retrieved"] if chunk["chunk_id"] not in smallest_ids]
    if largest:
        extra = ", ".join(f"`{chunk['chunk_id']}` ({chunk['score']:.3f})" for chunk in largest)
        holders = [chunk for chunk in largest if chunk.get("expected_keywords_in_chunk")]
        if holders:
            notes = "; ".join(
                f"`{chunk['chunk_id']}` contains {', '.join(chunk['expected_keywords_in_chunk'])}" for chunk in holders
            )
            effect = (
                f"They widen the context handed to the generator ({notes}), which helps questions whose answer is "
                "spread over several passages but also adds text that can dilute the prompt."
            )
        else:
            effect = (
                "None of them contains an expected keyword, so they add context that the generator has to read "
                "without adding evidence for this question."
            )
        commentary.append(f"The {len(largest)} chunk(s) added at k={runs[-1]['k']} are {extra}. {effect}")
    return "\n\n".join([f"**Effect of k on `{ablation['question_id']}`** (chunk size {ablation['chunk_size']}, overlap {ablation['overlap']}).", table, *commentary])


def ablation_chunking_section(ablation: dict) -> str:
    rows = []
    for run in ablation["runs"]:
        rows.append(
            [
                f"{run['chunk_size']} / {run['overlap']}",
                run["num_chunks"],
                f"{run['mean_chunk_words']:.0f} / {run['max_chunk_words']}",
                f"{run['gate']['top_score']:.3f}",
                ", ".join(chunk["chunk_id"] for chunk in run["retrieved"]),
                _status(run),
                _yes_no(run["checks"]["expected_sources_retrieved"]),
                f"{len(run['keywords_found'])}/{len(run['expected_keywords'])}",
                _short(run["answer"], 160),
            ]
        )
    table = render_markdown_table(
        [
            "chunk_size / overlap",
            "Chunks in corpus",
            "Mean / max words",
            "Top-1 cosine",
            "Retrieved chunk ids",
            "Status",
            "Expected source retrieved",
            "Keywords in answer",
            "Answer (excerpt)",
        ],
        rows,
    )
    comparison = " ".join(
        f"With chunk size {run['chunk_size']} the corpus has {run['num_chunks']} chunks "
        f"(mean {run['mean_chunk_words']:.0f} words), the best match scores {run['gate']['top_score']:.3f} and the "
        f"run is {_status(run)} with {len(run['keywords_found'])} of {len(run['expected_keywords'])} expected keywords."
        for run in ablation["runs"]
    )
    text = (
        f"**Effect of chunking on `{ablation['question_id']}`** (k = {ablation['k']}, search `{ablation['method']}`, "
        "same embedder). Each configuration is a separate index over the same files.\n\n"
        f"{table}\n\n{comparison} Small chunks give the embedder a focused unit, so a short passage that states the "
        "fact scores high and the prompt stays small; a fact that is split across a window boundary loses context. "
        "Large chunks keep the surrounding explanation (a table together with the sentence that interprets it) but "
        "mix more topics into one vector, which lowers the similarity of the best chunk and makes the generator "
        "pick the relevant sentence out of more text."
    )
    return text


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _index_origin(bundle: IndexBundle) -> str:
    """How the index was obtained, with the original build time for a cached one."""
    if not bundle.loaded_from_cache:
        return f"built in {bundle.build_seconds:.1f} s"
    seconds = None
    if bundle.cache_dir is not None:
        try:
            seconds = json.loads((bundle.cache_dir / "meta.json").read_text(encoding="utf-8")).get("build_seconds")
        except (OSError, ValueError):
            seconds = None
    if seconds:
        return f"loaded from cache (first built in {float(seconds):.1f} s)"
    return "loaded from cache"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = lambda message: print(message, file=sys.stderr, flush=True)  # noqa: E731 - progress goes to stderr

    try:
        config = load_config(args.config)
        config = apply_cli_overrides(config, args)
        if args.extractive_only:
            set_setting(config, "generator.mode", "extractive")
        questions_path = args.questions or get_setting(config, "paths.questions_file", "rag_questions.json")
        questions = load_questions(questions_path)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    docs_dir = Path(get_setting(config, "paths.docs_dir", "data/labs"))
    problems = validate_sources(questions, docs_dir)
    if args.validate_sources:
        if problems:
            print("Source validation failed:", file=sys.stderr)
            for problem in problems:
                print(f"  WARNING: {problem}", file=sys.stderr)
            return 1
        expected = sum(len(question.get("expected_sources", [])) for question in questions)
        print(f"OK: all {expected} expected source(s) of {len(questions)} question(s) exist under {docs_dir}.")
        return 0
    for problem in problems:
        log(f"WARNING: {problem}")

    method = get_setting(config, "search.default_method", "hnsw")
    default_k = int(get_setting(config, "search.default_k", 5))
    mode = get_setting(config, "generator.mode", "auto")
    use_cache = not args.no_cache
    evaluation_settings = get_setting(config, "evaluation", {}) or {}
    ablation_id = get_setting(evaluation_settings, "ablation_question_id", "q1_factual")
    k_values = [int(value) for value in get_setting(evaluation_settings, "ablation_k_values", [2, 5])]
    chunk_configs = [tuple(int(v) for v in pair) for pair in get_setting(evaluation_settings, "ablation_chunk_configs", [[100, 20], [200, 40]])]
    ablation_item = next((question for question in questions if question["id"] == ablation_id), None)
    if ablation_item is None:
        print(f"error: evaluation.ablation_question_id '{ablation_id}' is not defined in {questions_path}.", file=sys.stderr)
        return 2

    started = time.perf_counter()
    bundle = build_or_load_index(config, use_cache=use_cache, log=log)
    log(f"[evaluate] answering {len(questions)} questions (method={method}, k={default_k}, generator mode={mode})")
    records = [evaluate_question(bundle, item, config, k=None, mode=mode, use_cache=use_cache) for item in questions]

    log(f"[evaluate] k ablation on {ablation_id}: {k_values}")
    k_runs = [evaluate_question(bundle, ablation_item, config, k=value, mode=mode, use_cache=use_cache) for value in k_values]
    for run in k_runs:  # which retrieved chunks hold an expected keyword (for the commentary)
        for hit in run["retrieved"]:
            text = bundle.chunk_by_id(hit["chunk_id"]).text
            hit["expected_keywords_in_chunk"] = [
                keyword for keyword in run["expected_keywords"] if _normalise(keyword) in _normalise(text)
            ]

    chunk_runs = []
    for chunk_size, overlap in chunk_configs:
        log(f"[evaluate] chunking ablation: chunk_size={chunk_size} overlap={overlap}")
        variant = build_or_load_index(config, chunk_size=chunk_size, overlap=overlap, use_cache=use_cache, log=log)
        lengths = [len(chunk.text.split()) for chunk in variant.chunks]
        record = evaluate_question(variant, ablation_item, config, k=None, mode=mode, use_cache=use_cache)
        chunk_runs.append(
            {
                **record,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "num_chunks": variant.num_chunks,
                "mean_chunk_words": sum(lengths) / len(lengths),
                "max_chunk_words": max(lengths),
            }
        )

    generator_config = get_setting(config, "generator", {}) or {}
    agreement = search_agreement(bundle, config, questions)
    evaluation = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "method": method,
        "k": default_k,
        "min_similarity": get_setting(config, "rag.min_similarity", 0.35),
        "chunk_size": bundle.chunk_size,
        "overlap": bundle.overlap,
        "embedding_backend": bundle.backend,
        "generator": describe_generator(generator_config, cache_enabled=bool(get_setting(generator_config, "use_cache", True)) and use_cache),
        "questions": records,
        "search_methods": agreement,
        "ablation_k": {
            "question_id": ablation_id,
            "method": method,
            "chunk_size": bundle.chunk_size,
            "overlap": bundle.overlap,
            "k_values": k_values,
            "runs": k_runs,
        },
        "ablation_chunking": {
            "question_id": ablation_id,
            "method": method,
            "k": default_k,
            "chunk_configs": [list(pair) for pair in chunk_configs],
            "runs": chunk_runs,
        },
    }

    print(rag_cases_section(evaluation))
    print()
    print(search_methods_section(evaluation["search_methods"]))
    print()
    print(ablation_k_section(evaluation["ablation_k"]))
    print()
    print(ablation_chunking_section(evaluation["ablation_chunking"]))

    output = Path(args.output) if args.output else Path(get_setting(config, "paths.results_dir", "results")) / RESULTS_FILE
    save_json(output, evaluation)
    print(f"\nSaved {output}")
    if not args.no_report:
        for section_id, content in (
            (SECTION_CORPUS, corpus_section(bundle, config, f"Index {_index_origin(bundle)}.")),
            (SECTION_SEARCH, search_methods_section(evaluation["search_methods"])),
            (SECTION_CASES, rag_cases_section(evaluation)),
            (SECTION_K, ablation_k_section(evaluation["ablation_k"])),
            (SECTION_CHUNKING, ablation_chunking_section(evaluation["ablation_chunking"])),
        ):
            if replace_report_section(REPORT_PATH, section_id, content):
                print(f"Updated the '{section_id}' section of {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
