#!/usr/bin/env python3
"""Benchmark: exact cosine k-NN against the from-scratch HNSW index.

The vectors and queries are synthetic, seeded and L2-normalized, so every run
with the same ``benchmark`` section in ``config.yaml`` is reproducible:

* ``num_vectors`` random document vectors (dimension ``dim``),
* ``num_queries`` random query vectors,
* Recall@k of every method against the exact result, and the mean query time
  measured with ``time.perf_counter()`` after a warm-up pass,
* a full HNSW query trace for query 0.

Results are printed as a Markdown table, saved to ``results/benchmark_results.json``
and written into the ``benchmark`` and ``hnsw_trace`` sections of ``REPORT.md``.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.chunking import chunk_id_for
from src.config import get_setting, load_config, set_setting, validate_benchmark_config
from src.exact_search import exact_knn
from src.hnsw import HNSWIndex
from src.rag import describe_search_trace
from src.storage import replace_report_section, render_markdown_table, save_json

REPORT_PATH = "REPORT.md"
REPORT_SECTION = "benchmark"
REPORT_SECTION_TRACE = "hnsw_trace"
RESULTS_FILE = "benchmark_results.json"


@dataclass
class MethodResult:
    method: str  # "exact" | "hnsw"
    label: str  # row label of the report table
    ef: int | None
    mean_recall: float
    mean_query_ms: float
    median_query_ms: float
    mean_visited_nodes: float | None  # HNSW only: nodes visited by the layer-0 beam


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark exact k-NN against HNSW (from scratch) on synthetic vectors.")
    parser.add_argument("--config", default="config.yaml", help="path to the YAML configuration file (default: config.yaml)")
    parser.add_argument("--num-vectors", type=int, dest="num_vectors", help="override benchmark.num_vectors")
    parser.add_argument("--dim", type=int, help="override benchmark.dim")
    parser.add_argument("--num-queries", type=int, dest="num_queries", help="override benchmark.num_queries")
    parser.add_argument("--ef", type=int, action="append", dest="ef_values", help="override benchmark.ef_values (repeatable)")
    parser.add_argument("--seed", type=int, help="override benchmark.seed")
    parser.add_argument("--repeats", type=int, default=3, help="timed repetitions per query (default: 3)")
    parser.add_argument("--output", help="JSON output path (default: <results_dir>/benchmark_results.json)")
    parser.add_argument(
        "--report-section",
        dest="report_section",
        default=REPORT_SECTION,
        help=f"REPORT.md section to update (default: {REPORT_SECTION}; the trace goes to '{REPORT_SECTION_TRACE}')",
    )
    parser.add_argument("--no-report", dest="no_report", action="store_true", help="do not update REPORT.md")
    return parser


def unit_vectors(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Standard-normal rows scaled to unit length (cosine similarity = dot product)."""
    vectors = rng.standard_normal(shape).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def recall_at_k(approximate: Sequence[tuple[str, float]], exact: Sequence[tuple[str, float]], k: int) -> float:
    """Fraction of the exact top-k ids that the approximate result also returns."""
    exact_ids = {chunk_id for chunk_id, _ in exact}
    hits = sum(1 for chunk_id, _ in approximate if chunk_id in exact_ids)
    return hits / k


def benchmark(params: dict, repeats: int = 3) -> dict:
    """Run every method over every query and return the complete result dictionary."""
    num_vectors, dim = int(params["num_vectors"]), int(params["dim"])
    num_queries, k = int(params["num_queries"]), int(params["k"])
    seed, m = int(params["seed"]), int(params["hnsw_m"])
    ef_values = [int(ef) for ef in params["ef_values"]]

    rng = np.random.default_rng(seed)
    vectors = unit_vectors(rng, (num_vectors, dim))
    queries = unit_vectors(rng, (num_queries, dim))
    chunk_ids = [chunk_id_for("bench", i) for i in range(num_vectors)]

    started = time.perf_counter()
    index = HNSWIndex(vectors, chunk_ids, m=m, default_ef=max(ef_values), seed=seed)
    build_seconds = time.perf_counter() - started
    ground_truth = [exact_knn(query, vectors, chunk_ids, k) for query in queries]

    methods: list[MethodResult] = []
    per_query: list[dict] = [{"query_index": i} for i in range(num_queries)]
    for method, ef in [("exact", None)] + [("hnsw", ef) for ef in ef_values]:
        if method == "exact":

            def run(query: np.ndarray, _k: int = k) -> list[tuple[str, float]]:
                return exact_knn(query, vectors, chunk_ids, _k)

        else:

            def run(query: np.ndarray, _ef: int = ef, _k: int = k) -> list[tuple[str, float]]:
                return index.search(query, _k, ef=_ef)

        for query in queries:  # warm-up: populate caches and JIT-free code paths before timing
            run(query)

        query_ms: list[float] = []
        recalls: list[float] = []
        for position, query in enumerate(queries):
            times = []
            for _ in range(repeats):
                started = time.perf_counter()
                result = run(query)
                times.append((time.perf_counter() - started) * 1000.0)
            mean_ms = sum(times) / len(times)
            query_ms.append(mean_ms)
            recalls.append(recall_at_k(result, ground_truth[position], k))
            key = "exact" if method == "exact" else f"hnsw_ef{ef}"
            per_query[position][f"{key}_ms"] = round(mean_ms, 4)
            per_query[position][f"{key}_recall"] = round(recalls[-1], 4)

        visited = None
        if method == "hnsw":
            counts = [index.search(query, k, ef=ef, record_trace=True)[1].layer0_visited_count for query in queries]
            visited = sum(counts) / len(counts)
        label = "Exact k-NN" if method == "exact" else f"HNSW (ef={ef})"
        methods.append(
            MethodResult(
                method=method,
                label=label,
                ef=ef,
                mean_recall=sum(recalls) / len(recalls),
                mean_query_ms=sum(query_ms) / len(query_ms),
                median_query_ms=statistics.median(query_ms),
                mean_visited_nodes=visited,
            )
        )

    trace_ef = max(ef_values)
    trace_results, trace = index.search(queries[0], k, ef=trace_ef, record_trace=True)
    return {
        "params": {**params, "repeats": repeats},
        "index": {
            "num_nodes": index.num_nodes,
            "m": m,
            "build_seconds": round(build_seconds, 4),
            "level_histogram": index.level_histogram(),
            "entry_point": index.entry_point,
            "entry_point_level": index.node_levels[index.entry_point] if index.entry_point is not None else None,
            "layer0_mean_degree": round(index.stats()["layer0_mean_degree"], 3),
        },
        "methods": [asdict(entry) for entry in methods],
        "per_query": per_query,
        "query_trace": {
            "query_index": 0,
            "ef": trace_ef,
            "recall_at_k": recall_at_k(trace_results, ground_truth[0], k),
            "returned": [(chunk_id, round(float(score), 4)) for chunk_id, score in trace_results],
            "exact": [(chunk_id, round(float(score), 4)) for chunk_id, score in ground_truth[0]],
            **trace.to_dict(),
        },
    }


def results_table(results: dict) -> str:
    k = results["params"]["k"]
    rows = [
        [entry["label"], f"{entry['mean_recall']:.4f}", f"{entry['mean_query_ms']:.4f}", f"{entry['median_query_ms']:.4f}"]
        for entry in results["methods"]
    ]
    return render_markdown_table(
        ["Method", f"Mean Recall@{k}", "Mean Query Time (ms)", "Median Query Time (ms)"], rows, align="left"
    )


def trade_off_text(results: dict) -> str:
    """Explain the recall-latency trade-off using the measured numbers."""
    methods = results["methods"]
    k = results["params"]["k"]
    exact = next(entry for entry in methods if entry["method"] == "exact")
    hnsw = [entry for entry in methods if entry["method"] == "hnsw"]
    index_info = results["index"]
    num_nodes = index_info["num_nodes"]
    low, high = hnsw[0], hnsw[-1]
    gain = high["mean_recall"] - low["mean_recall"]
    slowdown = high["median_query_ms"] / low["median_query_ms"] if low["median_query_ms"] else float("inf")
    sweep = "; ".join(
        f"ef={entry['ef']}: recall {entry['mean_recall']:.3f}, median {entry['median_query_ms']:.3f} ms, "
        f"{entry['mean_visited_nodes']:.0f} nodes visited"
        for entry in hnsw
    )
    first = (
        f"Raising the beam width from ef={low['ef']} to ef={high['ef']} lifts the mean Recall@{k} from "
        f"{low['mean_recall']:.3f} to {high['mean_recall']:.3f} ({gain:+.3f}) while the median query time grows from "
        f"{low['median_query_ms']:.3f} ms to {high['median_query_ms']:.3f} ms ({slowdown:.2f}x). Per beam width: {sweep}. "
        "A larger `ef` means the layer-0 beam keeps more candidates and keeps expanding while any unexplored neighbour "
        "could still enter that set, so the search visits more nodes and is more likely to reach every true nearest "
        "neighbour; the time per query follows the number of visited nodes."
    )
    fraction = high["mean_visited_nodes"] / num_nodes
    exact_faster = exact["median_query_ms"] < high["median_query_ms"]
    second = (
        f"Exact search is exact by definition (recall {exact['mean_recall']:.3f}) and takes "
        f"{exact['median_query_ms']:.3f} ms per query (median; mean {exact['mean_query_ms']:.3f} ms): one vectorised "
        f"matrix-vector product over all {num_nodes:,} vectors. At this size that makes it "
        + ("faster than HNSW at every beam width measured" if exact_faster else f"slower than HNSW at ef={high['ef']}")
        + f". HNSW pays Python-level heap and set operations for every node it visits; at ef={high['ef']} it visits only "
        f"{fraction:.1%} of the index, so its query time is tied to the number of visited nodes, which grows much more "
        "slowly than the index itself. Whether that outweighs the per-node cost of interpreted Python depends on the "
        "size of the corpus and on the beam width that is needed for an acceptable recall."
    )
    return "\n\n".join([first, second])


def trace_lines(trace: dict, num_nodes: int) -> list[str]:
    """Human-readable version of the HNSW query trace plus its outcome against exact search."""
    lines = describe_search_trace(trace, num_nodes)
    returned = [chunk_id for chunk_id, _ in trace["returned"]]
    missing = [chunk_id for chunk_id, _ in trace["exact"] if chunk_id not in returned]
    lines.append(
        f"- Result: Recall@{trace['k']} = {trace['recall_at_k']:.1f}; returned {', '.join(returned[:5])}, ...; "
        + (f"missed exact neighbours: {', '.join(missing)}." if missing else "all exact neighbours were found.")
    )
    return lines


def trace_explanation(trace: dict, index_info: dict) -> str:
    """Interpret the recorded trace using its own numbers (no hard-coded node ids)."""
    num_nodes = int(index_info["num_nodes"])
    transitions = trace.get("layer_transitions") or []
    parts = [
        f"Every query starts at the entry point, node {trace['entry_point_id']}, the node with the highest level "
        f"(layer {trace['entry_point_level']}); no search is needed to find it."
    ]
    if transitions:
        walks = "; ".join(
            f"layer {item['layer']}: {item['num_hops']} hop(s) from node {item['start_node']} to node "
            f"{item['exit_node']}, similarity {item['exit_score']:.4f}"
            for item in transitions
        )
        parts.append(
            f"On the upper layers the search only greedily walks to the neighbour that is closest to the query "
            f"and stops when no neighbour improves the score ({walks}). These layers hold few nodes, so each step "
            "is cheap and the walk cannot get stuck in a local optimum as easily as it could on layer 0."
        )
    else:
        parts.append("The entry point already sits on layer 0, so there was no upper-layer descent.")
    visited = int(trace["layer0_visited_count"])
    computations = int(trace["similarity_computations"])
    parts.append(
        f"The descent leaves the search at a node that is already close to the query, from where the layer-0 beam "
        f"(width ef={trace['ef_search']}) explores the dense graph. It visited {visited} of the {num_nodes} nodes and "
        f"evaluated {computations} node similarities, i.e. {computations / num_nodes:.1%} of the {num_nodes} that an "
        "exact scan computes, and kept "
        f"{len(trace.get('final_candidates') or [])} candidates from which the best {trace['k']} are returned. "
        "The beam stops as soon as the best unexpanded candidate is farther from the query than the worst node of the "
        "ef kept so far, because then no unexplored neighbour can still enter the result."
    )
    return "\n\n".join(parts)


def trace_section(results: dict) -> str:
    """Content of the ``hnsw_trace`` report section: the recorded query trace and its reading."""
    trace = results["query_trace"]
    index_info = results["index"]
    params = results["params"]
    layers = ", ".join(str(count) for count in reversed(index_info["level_histogram"]))
    intro = (
        f"**Recorded trace of query {trace['query_index']}** (ef={trace['ef']}, k={trace['k']}, M={params['hnsw_m']}, "
        f"seed {params['seed']}). The index holds {index_info['num_nodes']:,} nodes in "
        f"{len(index_info['level_histogram'])} layers ({layers} nodes from the top layer down to layer 0). "
        "A node id is the position of a vector in the insertion order, i.e. node 12 is the vector with the id "
        "`bench_c0012`; similarities are cosine similarities."
    )
    lines = trace_lines(trace, index_info["num_nodes"])
    return f"{intro}\n\n" + "\n".join(lines) + f"\n\n**Reading the trace.** {trace_explanation(trace, index_info)}"


def report_section(results: dict) -> str:
    params = results["params"]
    index_info = results["index"]
    setup = (
        f"**Setup.** {params['num_vectors']:,} synthetic document vectors of dimensionality {params['dim']} and "
        f"{params['num_queries']} queries were drawn from a standard normal distribution with seed {params['seed']} and "
        f"L2-normalised, so a cosine similarity is a plain dot product. The HNSW index uses M = {params['hnsw_m']} "
        f"and has {len(index_info['level_histogram'])} layers holding {', '.join(str(n) for n in reversed(index_info['level_histogram']))} "
        f"nodes from the top layer down to layer 0; building it took {index_info['build_seconds']:.2f} s. Every method "
        f"was run once for warm-up and then timed {params['repeats']} times per query with `time.perf_counter()`; "
        f"the table reports the mean over all {params['num_queries']} queries. Recall@{params['k']} is the fraction of the "
        f"exact top-{params['k']} ids that a method also returns."
    )
    return f"{setup}\n\n{results_table(results)}\n\n**Recall-latency trade-off.** {trade_off_text(results)}"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        for flag, key in (("num_vectors", "num_vectors"), ("dim", "dim"), ("num_queries", "num_queries"), ("seed", "seed")):
            value = getattr(args, flag)
            if value is not None:
                set_setting(config, f"benchmark.{key}", value)
        if args.ef_values:
            set_setting(config, "benchmark.ef_values", args.ef_values)
        params = validate_benchmark_config(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Benchmark: {params['num_vectors']:,} vectors x {params['dim']} dims, {params['num_queries']} queries, "
        f"k={params['k']}, M={params['hnsw_m']}, seed={params['seed']}, ef={params['ef_values']}"
    )
    results = benchmark(params, repeats=max(1, args.repeats))
    index_info = results["index"]
    print(f"Built HNSW index in {index_info['build_seconds']:.2f} s; layers (top -> 0): {list(reversed(index_info['level_histogram']))}")
    print()
    print(results_table(results))
    print()
    print(trade_off_text(results))
    trace = results["query_trace"]
    print()
    print(f"HNSW query trace for query {trace['query_index']} (ef={trace['ef']}):")
    print("\n".join(trace_lines(trace, index_info["num_nodes"])))

    output = Path(args.output) if args.output else Path(get_setting(config, "paths.results_dir", "results")) / RESULTS_FILE
    save_json(output, results)
    print(f"\nSaved {output}")
    if not args.no_report:
        if replace_report_section(REPORT_PATH, args.report_section, report_section(results)):
            print(f"Updated the '{args.report_section}' section of {REPORT_PATH}")
        if args.report_section == REPORT_SECTION:  # the trace belongs to the main benchmark only
            if replace_report_section(REPORT_PATH, REPORT_SECTION_TRACE, trace_section(results)):
                print(f"Updated the '{REPORT_SECTION_TRACE}' section of {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
