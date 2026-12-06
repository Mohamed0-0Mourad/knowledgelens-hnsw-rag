"""Exact cosine k-NN search with NumPy.

Vectors are assumed to be L2-normalized (every embedder in ``embeddings.py``
returns such vectors), so the cosine similarity between the query and a
document is a plain matrix-vector dot product.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

ZERO_NORM_EPS = 1e-12


def rank_top_k(scores: np.ndarray, chunk_ids: Sequence[str], k: int) -> list[int]:
    """Indices of the ``k`` largest scores, ordered by ``(-score, chunk_id)``.

    Equivalent to ``sorted(range(n), key=lambda i: (-scores[i], chunk_ids[i]))[:k]``
    but vectorized: ``np.argpartition`` isolates the top-k set in O(n), and the
    Python-level tie-break by ``chunk_id`` only runs on the (rare) scores that
    are exactly equal to the cut-off value.  The result is therefore
    deterministic even when scores tie at the boundary.
    """
    scores = np.asarray(scores, dtype=np.float32)
    n = int(scores.shape[0])
    k = min(int(k), n)
    if k <= 0:
        return []
    if k < n:
        top_set = np.argpartition(scores, n - k)[n - k:]
        cutoff = float(scores[top_set].min())
        certain = np.flatnonzero(scores > cutoff).tolist()  # strictly above the cut-off: always kept
        tied = sorted(np.flatnonzero(scores == cutoff).tolist(), key=lambda i: chunk_ids[i])
    else:
        certain, tied = [], list(range(n))
    chosen = certain + tied[: k - len(certain)]
    return sorted(chosen, key=lambda i: (-float(scores[i]), chunk_ids[i]))


def exact_knn(
    query_vec: np.ndarray,
    doc_vectors: np.ndarray,
    chunk_ids: list[str],
    k: int,
) -> list[tuple[str, float]]:
    """Return the exact top-``k`` ``(chunk_id, cosine_similarity)`` pairs.

    Results are sorted by descending similarity; ties are broken by ascending
    ``chunk_id`` so the output is deterministic.

    Raises
    ------
    ValueError
        If ``k <= 0`` or ``k`` exceeds the number of indexed chunks, or if the
        shapes of ``doc_vectors`` and ``chunk_ids`` disagree.
    """
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer (got {k!r}).")
    if k > len(chunk_ids):
        raise ValueError(f"k ({k}) cannot exceed the number of indexed chunks ({len(chunk_ids)}).")

    query = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    if float(np.linalg.norm(query)) < ZERO_NORM_EPS:
        return []  # degenerate query (empty or out-of-vocabulary): nothing can be similar to it

    docs = np.asarray(doc_vectors, dtype=np.float32)
    if docs.ndim != 2:
        raise ValueError(f"doc_vectors must be a 2-D array, got shape {docs.shape}.")
    if docs.shape[0] != len(chunk_ids):
        raise ValueError(f"doc_vectors holds {docs.shape[0]} rows but chunk_ids has {len(chunk_ids)} entries.")
    if docs.shape[1] != query.shape[0]:
        raise ValueError(f"Dimension mismatch: documents have {docs.shape[1]} dims, query has {query.shape[0]}.")

    scores = docs @ query  # cosine similarity: both sides are unit vectors
    order = rank_top_k(scores, chunk_ids, k)
    return [(chunk_ids[i], float(scores[i])) for i in order]
