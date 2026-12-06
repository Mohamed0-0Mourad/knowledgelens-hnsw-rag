"""YAML configuration loading and CLI-override merging.

Every tunable of KnowledgeLens lives in ``config.yaml``.  The command line can
override individual settings; ``apply_cli_overrides`` writes those overrides
into a deep copy of the loaded configuration so that the original is never mutated.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml

DEFAULT_CONFIG_PATH = "config.yaml"

#: Maps an argparse destination (CLI flag) to its dotted path in ``config.yaml``.
CLI_TO_CONFIG_PATH: dict[str, str] = {
    "method": "search.default_method",
    "k": "search.default_k",
    "chunk_size": "chunking.chunk_size",
    "overlap": "chunking.overlap",
    "threshold": "rag.min_similarity",
    "docs_dir": "paths.docs_dir",
}

VALID_EMBEDDING_BACKENDS = ("fastembed", "tfidf")
VALID_SEARCH_METHODS = ("exact", "hnsw")
VALID_GENERATOR_MODES = ("auto", "extractive")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load ``config.yaml`` and return it as a plain dictionary.

    Raises
    ------
    FileNotFoundError
        If the file does not exist (the message explains how to fix it).
    ValueError
        If the file is not a YAML mapping.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {path}. Run KnowledgeLens from the project root, "
            f"pass an explicit path with --config, or copy the shipped config.yaml."
        )
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping at the top level.")
    return data


def get_setting(config: Mapping[str, Any], dotted_path: str, default: Any = None) -> Any:
    """Read a nested value with a dotted path, e.g. ``get_setting(cfg, "rag.min_similarity")``."""
    node: Any = config
    for part in dotted_path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def set_setting(config: dict[str, Any], dotted_path: str, value: Any) -> None:
    """Write a nested value in place, creating intermediate dictionaries when needed."""
    parts = dotted_path.split(".")
    node = config
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def _flag_value(args: Any, name: str) -> Any:
    """Read a flag from an argparse Namespace or a plain mapping (missing -> None)."""
    if isinstance(args, Mapping):
        return args.get(name)
    return getattr(args, name, None)


def apply_cli_overrides(config: Mapping[str, Any], args: Any) -> dict[str, Any]:
    """Return a new config with every non-``None`` CLI flag merged in.

    ``args`` is an ``argparse.Namespace`` (or a mapping) whose ``None`` values
    mean "flag not given, keep the config.yaml value".  Each flag is written to
    its nested position, e.g. ``--k`` to ``search.default_k``.
    """
    merged = copy.deepcopy(dict(config))
    for flag, dotted_path in CLI_TO_CONFIG_PATH.items():
        value = _flag_value(args, flag)
        if value is not None:
            set_setting(merged, dotted_path, copy.deepcopy(value))
    validate_config(merged)
    return merged


def validate_config(config: Mapping[str, Any]) -> None:
    """Fail fast on inconsistent settings with messages that name the fix."""
    chunk_size = get_setting(config, "chunking.chunk_size")
    overlap = get_setting(config, "chunking.overlap")
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunking.chunk_size must be a positive integer.")
    if not isinstance(overlap, int) or overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"chunking.overlap must satisfy 0 <= overlap < chunk_size (got overlap={overlap}, "
            f"chunk_size={chunk_size})."
        )

    backend = get_setting(config, "embedding.backend")
    if backend not in VALID_EMBEDDING_BACKENDS:
        raise ValueError(
            f"embedding.backend must be one of {VALID_EMBEDDING_BACKENDS}, got {backend!r}."
        )

    method = get_setting(config, "search.default_method")
    if method not in VALID_SEARCH_METHODS:
        raise ValueError(f"search.default_method must be one of {VALID_SEARCH_METHODS}, got {method!r}.")

    k = get_setting(config, "search.default_k")
    if not isinstance(k, int) or k <= 0:
        raise ValueError("search.default_k must be a positive integer.")

    min_similarity = get_setting(config, "rag.min_similarity")
    if not isinstance(min_similarity, (int, float)) or not 0.0 <= float(min_similarity) <= 1.0:
        raise ValueError("rag.min_similarity must be a number between 0 and 1.")

    min_keyword_overlap = get_setting(config, "rag.min_keyword_overlap")
    if not isinstance(min_keyword_overlap, int) or min_keyword_overlap < 1:
        raise ValueError("rag.min_keyword_overlap must be an integer >= 1.")

    mode = get_setting(config, "generator.mode")
    if mode not in VALID_GENERATOR_MODES:
        raise ValueError(f"generator.mode must be one of {VALID_GENERATOR_MODES}, got {mode!r}.")


def validate_benchmark_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the ``benchmark`` section after checking the assignment's minimum sizes."""
    bench = get_setting(config, "benchmark", {}) or {}
    minimums = {"num_vectors": 1000, "dim": 32, "num_queries": 10}
    for key, minimum in minimums.items():
        value = bench.get(key)
        if not isinstance(value, int) or value < minimum:
            raise ValueError(f"benchmark.{key} must be an integer >= {minimum} (got {value!r}).")
    for key in ("k", "hnsw_m", "seed"):
        if not isinstance(bench.get(key), int):
            raise ValueError(f"benchmark.{key} must be an integer (got {bench.get(key)!r}).")
    ef_values = bench.get("ef_values")
    if not isinstance(ef_values, list) or not ef_values or not all(isinstance(e, int) and e > 0 for e in ef_values):
        raise ValueError("benchmark.ef_values must be a non-empty list of positive integers.")
    if bench["k"] > bench["num_vectors"]:
        raise ValueError("benchmark.k cannot exceed benchmark.num_vectors.")
    return dict(bench)
