"""Simplified multi-layer HNSW index built from scratch with Python + NumPy.

The index is a stack of proximity graphs.  Every node belongs to layer 0; a
geometrically decaying fraction of nodes (sampled with a seeded RNG) is
promoted to layers ``1 .. node_level``.  A query first greedy-descends through
the sparse upper layers, then runs a best-first beam search of width ``ef`` on
layer 0.

Simplifications with respect to the full algorithm (Malkov & Yashunin, 2018):

* insertion links a new node to its ``M`` exactly nearest existing nodes in
  each layer (an exact scan of that layer) instead of an approximate search;
* when a neighbor exceeds its maximum degree it keeps its ``max_degree``
  most-similar neighbors (no diversity heuristic).

Both choices keep the implementation small, deterministic and easy to trace
while preserving the layered greedy/beam traversal that defines HNSW.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .embeddings import ZERO_NORM_EPS, l2_normalize_rows
from .exact_search import rank_top_k

MAX_LEVEL = 16  # level sampling can never exceed this value


@dataclass
class LayerTransition:
    """Greedy path taken by one query on one upper layer."""

    layer: int
    start_node: int
    hops: list[int]  # node ids visited on this layer, in order (start first, exit last)
    exit_node: int
    exit_score: float

    @property
    def num_hops(self) -> int:
        return max(0, len(self.hops) - 1)

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "start_node": self.start_node,
            "num_hops": self.num_hops,
            "path": list(self.hops),
            "exit_node": self.exit_node,
            "exit_score": self.exit_score,
        }


@dataclass
class SearchTrace:
    """Everything the traversal did for one query (filled when ``record_trace=True``)."""

    entry_point_id: int | None = None
    entry_point_level: int | None = None
    k: int = 0
    ef_search: int = 0
    layer_transitions: list[LayerTransition] = field(default_factory=list)
    layer0_visited_count: int = 0
    similarity_computations: int = 0
    exact_fallback_filled: int = 0
    final_candidates: list[tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "entry_point_id": self.entry_point_id,
            "entry_point_level": self.entry_point_level,
            "k": self.k,
            "ef_search": self.ef_search,
            "layer_transitions": [transition.to_dict() for transition in self.layer_transitions],
            "layer0_visited_count": self.layer0_visited_count,
            "similarity_computations": self.similarity_computations,
            "exact_fallback_filled": self.exact_fallback_filled,
            "final_candidates": [(chunk_id, float(score)) for chunk_id, score in self.final_candidates],
        }


class HNSWIndex:
    """A simplified HNSW index over L2-normalized vectors.

    Attributes
    ----------
    m : int
        Number of neighbors selected per layer at insertion (max degree ``M``
        on upper layers, ``2M`` on layer 0).
    default_ef : int
        Beam width used by :meth:`search` when no ``ef`` is given.
    seed : int
        Seed of the level-sampling RNG (the index is therefore reproducible).
    vectors : np.ndarray | None
        ``(N, D)`` float32 matrix of L2-normalized node vectors.
    chunk_ids : list[str]
        External id of every node (``chunk_ids[node]``).
    node_levels : list[int]
        Top layer of every node.
    layers : list[dict[int, list[int]]]
        Adjacency lists per layer: ``layers[l][node] -> list of neighbor ids``.
    entry_point : int | None
        Node with the highest level; every query starts there.
    """

    def __init__(
        self,
        vectors: np.ndarray | None = None,
        chunk_ids: Sequence[str] | None = None,
        m: int = 16,
        default_ef: int = 50,
        seed: int = 42,
    ) -> None:
        if int(m) < 2:
            raise ValueError("HNSW m must be >= 2.")
        self.m = int(m)
        self.default_ef = int(default_ef)
        self.seed = int(seed)
        self.vectors: np.ndarray | None = None
        self.chunk_ids: list[str] = []
        self.node_levels: list[int] = []
        self.layers: list[dict[int, list[int]]] = []
        self.entry_point: int | None = None
        self._rng = np.random.default_rng(self.seed)
        if vectors is not None:
            self.build(vectors, chunk_ids or [])

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def num_nodes(self) -> int:
        return len(self.chunk_ids)

    @property
    def top_layer(self) -> int:
        return len(self.layers) - 1

    def level_histogram(self) -> list[int]:
        """``level_histogram[l]`` = number of nodes that reach layer ``l``."""
        return [sum(1 for level in self.node_levels if level >= l) for l in range(len(self.layers))]

    def stats(self) -> dict:
        degrees = [len(neighbors) for neighbors in self.layers[0].values()] if self.layers else []
        return {
            "num_nodes": self.num_nodes,
            "m": self.m,
            "num_layers": len(self.layers),
            "entry_point": self.entry_point,
            "entry_point_level": self.node_levels[self.entry_point] if self.entry_point is not None else None,
            "level_histogram": self.level_histogram(),
            "layer0_mean_degree": (sum(degrees) / len(degrees)) if degrees else 0.0,
        }

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("_rng", None)  # the generator is recreated from the seed
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._rng = np.random.default_rng(self.seed)

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def _level_multiplier(self) -> float:
        return 1.0 / np.log(max(self.m, 2))

    def _sample_level(self) -> int:
        """Draw a node level from the geometric distribution used by HNSW."""
        m_l = self._level_multiplier()
        return min(MAX_LEVEL, int(np.floor(-np.log(max(float(self._rng.random()), 1e-12)) * m_l)))

    def build(self, vectors: np.ndarray, chunk_ids: Sequence[str]) -> "HNSWIndex":
        """Build the index by inserting ``vectors[0 .. N-1]`` sequentially."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError(f"vectors must be a non-empty 2-D array, got shape {vectors.shape}.")
        chunk_ids = [str(chunk_id) for chunk_id in chunk_ids]
        if len(chunk_ids) != vectors.shape[0]:
            raise ValueError(f"Got {vectors.shape[0]} vectors but {len(chunk_ids)} chunk ids.")
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("chunk_ids must be unique.")

        self.vectors = l2_normalize_rows(vectors)
        self.chunk_ids = chunk_ids
        self.node_levels = []
        self.layers = []
        self.entry_point = None
        self._rng = np.random.default_rng(self.seed)
        for idx in range(len(chunk_ids)):
            self._link(idx, self._sample_level())
        return self

    def insert(self, vector: np.ndarray, chunk_id: str, node_level: int | None = None) -> int:
        """Append one vector to the index and link it; returns its node id."""
        vec = l2_normalize_rows(np.asarray(vector, dtype=np.float32).reshape(1, -1))[0]
        if self.vectors is None:
            self.vectors = vec.reshape(1, -1)
        else:
            if vec.shape[0] != self.vectors.shape[1]:
                raise ValueError(f"Dimension mismatch: index has {self.vectors.shape[1]} dims, vector has {vec.shape[0]}.")
            self.vectors = np.vstack([self.vectors, vec])
        idx = len(self.chunk_ids)
        self.chunk_ids.append(str(chunk_id))
        self._link(idx, self._sample_level() if node_level is None else int(node_level))
        return idx

    def _link(self, idx: int, node_level: int) -> None:
        """Connect node ``idx`` (top layer ``node_level``) into every layer ``0 .. node_level``."""
        self.node_levels.append(node_level)
        while len(self.layers) <= node_level:
            self.layers.append({})
        if self.entry_point is None:  # very first node
            for layer in range(node_level + 1):
                self.layers[layer][idx] = []
            self.entry_point = idx
            return

        for layer in range(node_level + 1):
            adjacency = self.layers[layer]
            adjacency[idx] = []
            existing = [node for node in adjacency if node != idx]
            if not existing:
                continue
            max_degree = 2 * self.m if layer == 0 else self.m
            # Exact cosine similarities to every node already present in this layer.
            similarities = self.vectors[existing] @ self.vectors[idx]
            for position in rank_top_k(similarities, [self.chunk_ids[node] for node in existing], self.m):
                neighbor = existing[position]
                adjacency[idx].append(neighbor)
                adjacency[neighbor].append(idx)
                if len(adjacency[neighbor]) > max_degree:
                    adjacency[neighbor] = self._prune(neighbor, adjacency[neighbor], max_degree)

        if node_level > self.node_levels[self.entry_point]:
            self.entry_point = idx

    def _prune(self, node: int, neighbors: list[int], max_degree: int) -> list[int]:
        """Keep the ``max_degree`` most-similar neighbors of ``node``."""
        similarities = self.vectors[neighbors] @ self.vectors[node]
        positions = rank_top_k(similarities, [self.chunk_ids[neighbor] for neighbor in neighbors], max_degree)
        return [neighbors[position] for position in positions]

    # ------------------------------------------------------------------ #
    # Query
    # ------------------------------------------------------------------ #
    def search(
        self,
        query_vec: np.ndarray,
        k: int,
        ef: int | None = None,
        record_trace: bool = False,
    ):
        """Return the approximate top-``k`` ``[(chunk_id, score), ...]`` for ``query_vec``.

        With ``record_trace=True`` a ``(results, SearchTrace)`` tuple is
        returned instead.  ``ef`` overrides the beam width for this call.
        """
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k <= 0:
            raise ValueError(f"k must be a positive integer (got {k!r}).")
        if k > len(self.chunk_ids):
            raise ValueError(f"k ({k}) cannot exceed the number of indexed chunks ({len(self.chunk_ids)}).")
        ef_search = max(int(ef) if ef is not None else self.default_ef, k)
        trace = SearchTrace(k=int(k), ef_search=ef_search)

        if self.entry_point is None:
            return ([], trace) if record_trace else []
        query = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        query_norm = float(np.linalg.norm(query))
        if query_norm < ZERO_NORM_EPS:
            return ([], trace) if record_trace else []
        query = query / query_norm  # unit norm -> dot product is the cosine similarity

        similarity_cache: dict[int, float] = {}

        def similarity(node: int) -> float:
            if node not in similarity_cache:
                similarity_cache[node] = float(self.vectors[node] @ query)
                trace.similarity_computations += 1
            return similarity_cache[node]

        # --- Upper layers: greedy descent from the entry point down to layer 1.
        current = self.entry_point
        current_sim = similarity(current)
        trace.entry_point_id = current
        trace.entry_point_level = self.node_levels[current]
        for layer in range(self.node_levels[current], 0, -1):
            path = [current]
            while True:
                best_node, best_sim = None, current_sim
                for neighbor in self.layers[layer].get(current, ()):
                    score = similarity(neighbor)
                    if score > best_sim or (score == best_sim and best_node is not None and neighbor < best_node):
                        best_node, best_sim = neighbor, score
                if best_node is None:
                    break  # no neighbor is strictly closer: drop to the layer below
                current, current_sim = best_node, best_sim
                path.append(current)
            trace.layer_transitions.append(
                LayerTransition(layer=layer, start_node=path[0], hops=path, exit_node=current, exit_score=current_sim)
            )

        # --- Layer 0: best-first beam search with a bounded candidate set.
        # candidates: min-heap of (-sim, node)  -> the best unexpanded node is on top.
        # top_ef:     min-heap of ( sim, node)  -> the WORST of the best ef nodes is on top,
        #             so its score is the admission threshold and it is the one evicted.
        visited = {current}
        candidates = [(-current_sim, current)]
        top_ef = [(current_sim, current)]
        while candidates:
            neg_sim, node = heapq.heappop(candidates)
            node_sim = -neg_sim
            if len(top_ef) >= ef_search and node_sim < top_ef[0][0]:
                break  # every remaining candidate is worse than the current top-ef
            for neighbor in self.layers[0].get(node, ()):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                score = similarity(neighbor)
                if len(top_ef) < ef_search or score > top_ef[0][0]:
                    heapq.heappush(candidates, (-score, neighbor))
                    heapq.heappush(top_ef, (score, neighbor))
                    if len(top_ef) > ef_search:
                        heapq.heappop(top_ef)

        ranked = sorted(top_ef, key=lambda item: (-item[0], self.chunk_ids[item[1]]))
        results = [(self.chunk_ids[node], score) for score, node in ranked[:k]]
        trace.layer0_visited_count = len(visited)

        # The simplified graph is not guaranteed to be strongly connected.  If the
        # beam reached fewer than k nodes, complete the answer exactly and say so.
        if len(results) < k:
            unvisited = [node for node in range(len(self.chunk_ids)) if node not in visited]
            similarities = self.vectors[unvisited] @ query
            fill = sorted(zip(unvisited, similarities.tolist()), key=lambda item: (-item[1], self.chunk_ids[item[0]]))
            for node, score in fill[: k - len(results)]:
                results.append((self.chunk_ids[node], float(score)))
            trace.exact_fallback_filled = k - len(ranked[:k])
            results.sort(key=lambda item: (-item[1], item[0]))

        trace.final_candidates = [(self.chunk_ids[node], score) for score, node in ranked]
        return (results, trace) if record_trace else results

    def search_with_trace(self, query_vec: np.ndarray, k: int, ef: int | None = None) -> tuple[list[tuple[str, float]], SearchTrace]:
        """Convenience wrapper: always returns ``(results, trace)``."""
        return self.search(query_vec, k, ef=ef, record_trace=True)

    def knn(self, query_vec: np.ndarray, k: int, ef: int | None = None) -> list[tuple[str, float]]:
        """Alias for :meth:`search` without a trace (drop-in for ``exact_knn``)."""
        return self.search(query_vec, k, ef=ef, record_trace=False)
