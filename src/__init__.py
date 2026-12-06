"""KnowledgeLens: a from-scratch semantic search engine and RAG pipeline (CSAI302 Lab 09).

Modules
-------
chunking       Markdown heading-aware chunker with an adaptive sliding window.
embeddings     FastEmbed (BAAI/bge-small-en-v1.5) and TF-IDF embedders with L2 normalization.
exact_search   NumPy exact cosine k-NN.
hnsw           Simplified multi-layer HNSW index with a query trace recorder.
storage        On-disk vector DB cache (SHA-256 fingerprinted) and LLM response cache.
rag            Two-gate evidence filter, prompt builder, Groq/extractive generator, citation validator.
"""

__version__ = "1.0.0"
