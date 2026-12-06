#!/usr/bin/env python3
"""KnowledgeLens command line: semantic search and RAG over the CSAI302 course labs.

Examples
--------
    python main.py --question "How many pages does AVG(gpa) read in a column store?"
    python main.py -q "..." --method exact --k 3 --diagnostic
    python main.py                      # interactive question loop

Every flag overrides the matching key of ``config.yaml`` for this run only.
Run from the project root so that ``config.yaml`` and ``data/labs`` are found.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from src import __version__
from src.chunking import CorpusNotFoundError
from src.config import apply_cli_overrides, get_setting, load_config, set_setting
from src.rag import RAGResult, answer_question, describe_generator, describe_search_trace
from src.storage import IndexBundle, build_or_load_index

EXIT_OK = 0
EXIT_SETUP_ERROR = 2
EXIT_COMMANDS = {"exit", "quit", ":q"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "KnowledgeLens - semantic search and retrieval-augmented answering over the CSAI302 course labs. "
            "Without --question an interactive question loop is started."
        ),
    )
    parser.add_argument("-q", "--question", help="ask this single question and exit")
    parser.add_argument("--method", choices=("exact", "hnsw"), help="search method [search.default_method]")
    parser.add_argument("--k", type=int, help="number of chunks to retrieve [search.default_k]")
    parser.add_argument("--chunk-size", type=int, dest="chunk_size", help="chunk size in words [chunking.chunk_size]")
    parser.add_argument("--overlap", type=int, help="chunk overlap in words [chunking.overlap]")
    parser.add_argument(
        "--threshold", type=float, help="minimum cosine similarity accepted as evidence [rag.min_similarity]"
    )
    parser.add_argument("--docs-dir", dest="docs_dir", help="folder with the course Markdown files [paths.docs_dir]")
    parser.add_argument("--config", default="config.yaml", help="path to the YAML configuration file (default: config.yaml)")
    parser.add_argument(
        "--rebuild-index", dest="rebuild_index", action="store_true", help="ignore any cached index and rebuild it"
    )
    parser.add_argument(
        "--no-cache",
        dest="no_cache",
        action="store_true",
        help="do not read or write the vector DB cache or the LLM response cache",
    )
    parser.add_argument(
        "--extractive-only",
        dest="extractive_only",
        action="store_true",
        help="skip the LLM and answer with extracted evidence sentences only",
    )
    parser.add_argument(
        "--diagnostic",
        "--debug",
        dest="diagnostic",
        action="store_true",
        help="print the ranked chunks, the complete prompt, the validated answer and a stage-by-stage diagnosis",
    )
    return parser


def load_settings(args: argparse.Namespace) -> dict:
    """Load ``config.yaml`` and merge the command-line overrides into it."""
    config = apply_cli_overrides(load_config(args.config), args)
    if args.extractive_only:
        set_setting(config, "generator.mode", "extractive")
    return config


def describe_index(bundle: IndexBundle) -> str:
    origin = "loaded from cache" if bundle.loaded_from_cache else f"built in {bundle.build_seconds:.2f}s"
    if bundle.cache_dir is None:
        origin += ", not persisted (--no-cache)"
    return (
        f"[index] {bundle.num_files} Markdown file(s) -> {bundle.num_chunks} chunks | dim={bundle.embeddings.shape[1]} | "
        f"backend={bundle.backend} | chunk_size={bundle.chunk_size} overlap={bundle.overlap} | "
        f"HNSW layers={bundle.hnsw.level_histogram()} | {origin}"
    )


def generator_line(config: dict) -> str:
    """Generator mode, API key state and response cache setting for the banners."""
    return describe_generator(
        get_setting(config, "generator", {}) or {},
        cache_enabled=bool(get_setting(config, "generator.use_cache", True)),
    )


def ask(bundle: IndexBundle, question: str, config: dict, args: argparse.Namespace) -> RAGResult:
    return answer_question(bundle, question, config, mode=get_setting(config, "generator.mode", "auto"), use_cache=not args.no_cache)


def render_result(result: RAGResult, diagnostic: bool = False) -> str:
    lines = [f"Question: {result.question}", ""]
    if result.abstained:
        lines.append(f"Answer: {result.answer}")
        if result.retrieved:
            by_generator = result.abstention_reason in {"generator_insufficient_evidence", "no_valid_citations"}
            label = (
                "Retrieved chunks (passed the evidence gates, but the generator found no supported answer):"
                if by_generator
                else "Retrieved chunks (rejected by the evidence gates):"
            )
            lines.append("")
            lines.append(label)
            lines.extend(_chunk_line(chunk, result) for chunk in result.retrieved)
    else:
        lines.append("Answer:")
        lines.extend(f"  {line}" for line in result.answer.splitlines())
        lines.append("")
        lines.append("Sources:")
        lines.extend(_chunk_line(chunk, result) for chunk in result.retrieved)

    generator = result.generator + (", served from the response cache" if result.cache_hit else "")
    lines.append("")
    lines.append(
        f"Time: retrieval {result.retrieval_ms:.1f} ms | generation {result.generation_ms:.1f} ms | generator: {generator}"
    )
    if diagnostic:
        lines.extend(render_diagnostic(result))
    return "\n".join(lines)


def _chunk_line(chunk, result: RAGResult) -> str:
    cited = " [cited]" if chunk.chunk_id in result.citations else ""
    return f"  {chunk.rank}. [{chunk.chunk_id}] cosine={chunk.score:.3f} - {chunk.source_path} :: {chunk.section}{cited}"


def render_diagnostic(result: RAGResult) -> list[str]:
    trace = result.search_trace
    lines = ["", "--- diagnostic ---"]
    method = result.method + (f" (ef={trace['ef_search']}, k={trace['k']})" if trace else "")
    lines.append(f"Search method      : {method}")
    lines.append(f"Generator          : {result.generator} | {result.generator_note}")
    lines.append(f"Response cache     : {'hit' if result.cache_hit else 'miss'}")
    if trace:
        lines.append("HNSW trace:")
        lines.extend(f"  {line}" for line in describe_search_trace(trace, int(trace.get("num_nodes") or 0)))
    lines.append("Ranked chunks:")
    for chunk in result.retrieved:
        lines.append(f"  {chunk.rank}. {chunk.chunk_id}  cosine={chunk.score:.4f}  {chunk.source_path}  [{chunk.section}]")

    gate = result.gate
    gate1 = "passed" if gate.top_score >= gate.min_similarity and result.retrieved else "FAILED"
    gate2 = f"{'passed' if gate.passed else 'FAILED'} ({len(gate.matched_keywords)} of {len(gate.query_keywords)} keywords matched: {', '.join(gate.matched_keywords) or 'none'})"
    lines.append(f"Gate 1 (top score >= {gate.min_similarity:.2f}): {gate1} (top-1 = {gate.top_score:.4f})")
    lines.append(f"Gate 2a (keyword overlap >= {gate.min_keyword_overlap}): {gate2}")

    if result.prompt is not None:
        lines.append("Complete prompt (system + user):")
        lines.append("-----8<-----")
        lines.append(result.prompt.full)
        lines.append("-----8<-----")
    lines.append("Raw generator output:")
    lines.append(result.raw_answer if result.raw_answer else "(nothing was generated)")
    lines.append(
        f"Validated answer | citations: {', '.join(result.citations) or 'none'} | "
        f"invalid brackets stripped: {', '.join(result.stripped_citations) or 'none'}"
    )
    lines.append(result.answer)
    lines.append("Stage diagnosis:")
    lines.extend(f"  - {line}" for line in result.diagnostics)
    return lines


def run_interactive(bundle: IndexBundle, config: dict, args: argparse.Namespace) -> int:
    print(f"KnowledgeLens {__version__} - interactive mode")
    print(
        f"method={get_setting(config, 'search.default_method', 'hnsw')} k={get_setting(config, 'search.default_k', 5)} "
        f"threshold={get_setting(config, 'rag.min_similarity', 0.35)} | generator: {generator_line(config)}"
    )
    print("Type a question and press Enter; 'exit' or an empty line quits.")
    while True:
        try:
            question = input("question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return EXIT_OK
        if not question or question.lower() in EXIT_COMMANDS:
            return EXIT_OK
        print(render_result(ask(bundle, question, config, args), diagnostic=args.diagnostic))
        print()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = lambda message: print(message, file=sys.stderr, flush=True)  # noqa: E731 - status goes to stderr

    try:
        config = load_settings(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_SETUP_ERROR

    if args.question is not None and not args.question.strip():
        print("error: --question needs a non-empty question.", file=sys.stderr)
        return EXIT_SETUP_ERROR

    try:
        bundle = build_or_load_index(
            config, rebuild=args.rebuild_index, use_cache=not args.no_cache, log=log if args.diagnostic else None
        )
    except (CorpusNotFoundError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_SETUP_ERROR
    log(describe_index(bundle))

    if args.question is not None:
        print(render_result(ask(bundle, args.question.strip(), config, args), diagnostic=args.diagnostic))
        return EXIT_OK
    return run_interactive(bundle, config, args)


if __name__ == "__main__":
    sys.exit(main())
