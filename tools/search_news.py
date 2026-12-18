"""工具：混合检索已索引的新闻正文片段（RAG 的 Agent 入口）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .schemas import SearchNewsInput

# Agent 运行时装配点：测试可注入 fake retriever。
_retriever: Any = None
_owns_store: bool = False


def set_retriever(retriever: Any) -> None:
    """注入检索器（需实现 search(query, sector=..., date_from=..., date_to=..., limit=...)）。"""
    global _retriever, _owns_store
    _retriever = retriever
    _owns_store = False


def _default_retriever() -> Any:
    from rag.embed import get_embedder
    from rag.retrieve import HybridRetriever, get_reranker
    from rag.store import RAG_INDEX_PATH, RagStore

    if not Path(RAG_INDEX_PATH).exists():
        raise RuntimeError(
            "RAG 索引尚未构建，请先运行 python -m rag.index --cache data/news_cache.csv"
        )
    store = RagStore(RAG_INDEX_PATH)
    return HybridRetriever(store, get_embedder(), get_reranker())


def _get_retriever() -> Any:
    global _retriever, _owns_store
    if _retriever is None:
        _retriever = _default_retriever()
        _owns_store = True
    return _retriever


def search_news(input: SearchNewsInput) -> dict[str, Any]:
    """在已索引的新闻正文中混合检索相关片段（向量 + 关键词，RRF 融合后重排）。

    返回 {"query", "count", "items", "error"}。每条命中含片段正文、标题、
    发布时间、板块、来源与原文链接，用于核实归属、查同类历史事件或给日报配引用。
    """
    query = input.query.strip()
    if not query:
        return {"query": input.query, "count": 0, "items": [], "error": "query 为空"}
    try:
        retriever = _get_retriever()
        hits = retriever.search(
            query,
            sector=input.sector.strip() or None,
            date_from=input.date_from.strip() or None,
            date_to=input.date_to.strip() or None,
            limit=input.limit,
        )
    except Exception as exc:  # noqa: BLE001 - 工具边界：异常转 error 字段
        return {
            "query": query,
            "count": 0,
            "items": [],
            "error": f"{type(exc).__name__}: {exc}",
        }

    items = [
        {
            "title": hit.get("title", ""),
            "snippet": hit.get("snippet", ""),
            "publish_time": hit.get("publish_time", ""),
            "sector": hit.get("sector", ""),
            "source": hit.get("source", ""),
            "link": hit.get("link", ""),
            "news_key": hit.get("news_key", ""),
            "score": hit.get("score", 0.0),
        }
        for hit in hits
    ]
    return {"query": query, "count": len(items), "items": items, "error": None}
