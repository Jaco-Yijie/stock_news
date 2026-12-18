"""RAG 检索增强：切分、嵌入与索引存储（Phase 1）。"""
from __future__ import annotations

from rag.chunk import chunk_news, normalize_news_key
from rag.embed import (
    BGE_M3Embedder,
    Embedder,
    EmbedderUnavailableError,
    FakeEmbedder,
    get_embedder,
)
from rag.retrieve import HybridRetriever, IdentityReranker, BgeReranker, get_reranker, rrf_fuse
from rag.store import IndexStats, RagStore

__all__ = [
    "BGE_M3Embedder",
    "BgeReranker",
    "Embedder",
    "EmbedderUnavailableError",
    "FakeEmbedder",
    "HybridRetriever",
    "IdentityReranker",
    "IndexStats",
    "RagStore",
    "chunk_news",
    "get_embedder",
    "get_reranker",
    "normalize_news_key",
    "rrf_fuse",
]
