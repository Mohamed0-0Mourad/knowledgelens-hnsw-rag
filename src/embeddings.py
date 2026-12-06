"""Text embeddings: FastEmbed (BAAI/bge-small-en-v1.5) with an offline TF-IDF fallback.

Both backends expose the same two methods and the same contract:

* ``embed_documents(texts)`` -> ``(n, dim)`` float32 matrix
* ``embed_query(text)``      -> ``(dim,)``  float32 vector

Every vector is explicitly L2-normalized, so cosine similarity reduces to a dot
product.  A vector whose norm is below ``ZERO_NORM_EPS`` (empty text, or a query
made only of out-of-vocabulary words under TF-IDF) becomes an all-zero vector
instead of causing a division by zero.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
ZERO_NORM_EPS = 1e-12
# FastEmbed's default batch of 256 texts (each padded to 512 tokens) makes ONNX Runtime
# allocate more than 3 GB of intermediate activations; small batches keep the peak below roughly 0.5 GB.
EMBED_BATCH_SIZE = 16


# --------------------------------------------------------------------------- #
# L2 normalization
# --------------------------------------------------------------------------- #
def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return ``vec / ||vec||`` as float32; a (near) zero vector maps to all zeros."""
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < ZERO_NORM_EPS:
        return np.zeros_like(vec)
    return (vec / norm).astype(np.float32)


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Row-wise :func:`l2_normalize` for a ``(n, d)`` matrix (or a single ``(d,)`` vector)."""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        return l2_normalize(matrix)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2-D matrix, got shape {matrix.shape}.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms < ZERO_NORM_EPS, 1.0, norms)
    normalized = (matrix / safe).astype(np.float32)
    normalized[norms[:, 0] < ZERO_NORM_EPS] = 0.0
    return normalized


@runtime_checkable
class Embedder(Protocol):
    """Common interface of the FastEmbed and TF-IDF backends."""

    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


# --------------------------------------------------------------------------- #
# FastEmbed backend (dense, semantic)
# --------------------------------------------------------------------------- #
class FastEmbedEmbedder:
    """Dense embeddings from ``fastembed.TextEmbedding`` (default BAAI/bge-small-en-v1.5).

    The same ``embed`` call is used for passages and for raw question strings,
    as required by the assignment.  The model weights are downloaded once into
    FastEmbed's cache (``FASTEMBED_CACHE_PATH`` or the system temp folder).
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "fastembed is not installed. Install it with `pip install -r requirements.txt`, "
                "or switch to the offline backend by setting embedding.backend: tfidf in config.yaml."
            ) from exc
        self.model_name = model_name
        # enable_cpu_mem_arena=False keeps ONNX Runtime from holding its peak arena after a large batch.
        self._model = TextEmbedding(model_name=model_name, enable_cpu_mem_arena=False)
        probe = self.embed_documents(["dimension probe"])
        self.dim = int(probe.shape[1])

    @property
    def backend(self) -> str:
        return "fastembed"

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = np.stack(
            [
                np.asarray(vec, dtype=np.float32).reshape(-1)
                for vec in self._model.embed(list(texts), batch_size=EMBED_BATCH_SIZE)
            ]
        )
        return l2_normalize_rows(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


# --------------------------------------------------------------------------- #
# TF-IDF backend (offline fallback)
# --------------------------------------------------------------------------- #
class TfidfEmbedder:
    """Offline lexical embeddings from ``sklearn``'s ``TfidfVectorizer``.

    The vectorizer is fit on the corpus ``embed_text`` values and must be
    persisted together with the index (``tfidf.pkl``) so that queries reuse the
    same vocabulary and IDF weights.
    """

    def __init__(self, vectorizer=None) -> None:
        self._vectorizer = vectorizer
        self.dim = int(self._vectorizer.transform(["dimension probe"]).shape[1]) if vectorizer is not None else 0

    @property
    def backend(self) -> str:
        return "tfidf"

    @property
    def is_fitted(self) -> bool:
        return self._vectorizer is not None

    def fit(self, texts: Sequence[str]) -> "TfidfEmbedder":
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer()
        self._vectorizer.fit(list(texts))
        self.dim = int(len(self._vectorizer.vocabulary_))
        return self

    def _require_fitted(self) -> None:
        if self._vectorizer is None:
            raise RuntimeError("TfidfEmbedder must be fit on the corpus (or loaded from tfidf.pkl) before use.")

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self._require_fitted()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize_rows(self._vectorizer.transform(list(texts)).toarray())

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def create_embedder(backend: str, model_name: str = DEFAULT_MODEL_NAME) -> Embedder:
    """Instantiate an embedder backend by name (``"fastembed"`` or ``"tfidf"``)."""
    if backend == "fastembed":
        return FastEmbedEmbedder(model_name)
    if backend == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"Unknown embedding backend {backend!r}; expected 'fastembed' or 'tfidf'.")
