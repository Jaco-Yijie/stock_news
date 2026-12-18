"""混合检索：向量 top N + BM25/关键词 top N → RRF 融合 → rerank → top K。

- 元数据过滤（sector / date_from / date_to）在两侧检索前生效。
- 查询不改写（先做无改写基线，避免一上来就加 LLM 成本）。
- reranker 可替换：默认 IdentityReranker（不加载模型），生产可换 BgeReranker。
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter

from rag.cache import QueryCache
from typing import Any, Protocol, Sequence

from rag.embed import EmbedderUnavailableError, get_embedder
from rag.store import RagStore

RRF_K = 60
DEFAULT_CANDIDATES_PER_SIDE = 20
DEFAULT_FUSED_LIMIT = 10
DEFAULT_LIMIT = 5

_RESULT_FIELDS = (
    "id", "news_key", "chunk_index", "title", "snippet", "link",
    "publish_time", "sector", "source",
)


def _snippet_of(item: dict[str, Any]) -> str:
    if item.get("snippet"):
        return str(item["snippet"])
    text = str(item.get("text") or "")
    body = text.split("\n", 1)[1] if "\n" in text else text
    return body[:160]


def rrf_fuse(
    rankings: Sequence[Sequence[dict[str, Any]]],
    *,
    k: int = RRF_K,
    names: Sequence[str] = ("vector", "keyword"),
) -> list[dict[str, Any]]:
    """倒数排名融合：score = Σ 1/(k + rank)，同分按 id 升序稳定排序。"""
    merged: dict[Any, dict[str, Any]] = {}
    for index, ranking in enumerate(rankings):
        name = names[index] if index < len(names) else f"list{index}"
        for rank, item in enumerate(ranking, start=1):
            key = item.get("id")
            if key is None:
                continue
            entry = merged.get(key)
            if entry is None:
                entry = {**item, "score": 0.0, "sources": []}
                merged[key] = entry
            entry["score"] += 1.0 / (k + rank)
            if name not in entry["sources"]:
                entry["sources"].append(name)
    return sorted(merged.values(), key=lambda item: (-item["score"], item["id"]))


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> list[dict[str, Any]]: ...


@dataclass
class IdentityReranker:
    """无模型重排：保留 RRF 顺序。"""

    def rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return list(candidates)


class BgeReranker:
    """bge-reranker 交叉编码器重排；缺依赖时明确报错，不静默降级。"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except ImportError as exc:
            raise EmbedderUnavailableError(
                "缺少 sentence-transformers，无法加载 bge-reranker；"
                "请安装依赖或设置 RAG_RERANKER=identity"
            ) from exc
        self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not candidates:
            return []
        model = self._load()
        pairs = [
            (query, self._candidate_text(c))
            for c in candidates
        ]
        scores = model.predict(pairs)
        rescored = [
            {**candidate, "score": float(score)}
            for candidate, score in zip(candidates, scores)
        ]
        rescored.sort(key=lambda item: -item["score"])
        return rescored

    @staticmethod
    def _candidate_text(candidate: dict[str, Any]) -> str:
        # 优先使用含标题的完整块 text；若只有 title + snippet 则拼接，
        # 避免交叉编码器只看到截断正文而漏掉标题信息。
        text = str(candidate.get("text") or "").strip()
        if text:
            return text
        title = str(candidate.get("title") or "").strip()
        snippet = str(candidate.get("snippet") or "").strip()
        if title and snippet:
            return f"{title}\n{snippet}"
        return title or snippet


def get_reranker() -> Reranker:
    """按 RAG_RERANKER 环境变量装配重排器：identity（默认）或 bge。"""
    import os

    mode = os.environ.get("RAG_RERANKER", "identity").strip().casefold()
    if mode in ("identity", "none", "off", ""):
        return IdentityReranker()
    if mode in ("bge", "bge-reranker", "bge_reranker"):
        return BgeReranker()
    raise ValueError(f"未知的 RAG_RERANKER：{mode}（可选 identity / bge）")


_collector: ContextVar = ContextVar('rag_collector', default=None)


@contextmanager
def collect_searches(events: list[dict[str, Any]], source: str):
    """按调用上下文采集，不改变工具返回值，也不把埋点发给 LLM。"""
    token = _collector.set((events, source))
    try:
        yield
    finally:
        _collector.reset(token)


@dataclass
class HybridRetriever:
    store: RagStore
    embedder: Any = field(default_factory=get_embedder)
    reranker: Reranker = field(default_factory=IdentityReranker)
    candidates_per_side: int = DEFAULT_CANDIDATES_PER_SIDE
    fused_limit: int = DEFAULT_FUSED_LIMIT
    limit: int = DEFAULT_LIMIT
    cache: QueryCache = field(default_factory=QueryCache.from_env)

    def search(
        self,
        query: str,
        *,
        sector: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []
        top = self.limit if limit is None else max(0, limit)
        if top == 0:
            return []

        started = perf_counter()
        event = {'cache': 'off' if self.cache.mode == 'off' else 'miss', 'ok': False}
        filters = {'sector': sector, 'date_from': date_from, 'date_to': date_to}
        try:
            rows = self._search(query, top, filters, event)
            event['ok'] = True
            return rows
        finally:
            collector = _collector.get()
            if collector is not None:
                events, source = collector
                events.append({**event, 'source': source, 'total_ms': (perf_counter() - started) * 1000})

    def _search(self, query, top, filters, event):
        def timed(stage, fn, *args, **kwargs):
            start = perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                event[stage + '_ms'] = (perf_counter() - start) * 1000

        cache = self.cache
        key = (tuple(filters.values()) + (top, self.candidates_per_side, self.fused_limit), query)
        if cache.mode != 'off':
            version = (self.store, self.store.cache_version(), id(self.embedder),
                       getattr(self.embedder, 'model_name', None), getattr(self.embedder, 'dimension', None),
                       id(self.reranker), getattr(self.reranker, 'model_name', None))
            cache.invalidate_if_changed(version)
            hit = timed('exact', cache.exact, key)
            if hit is not None:
                event['cache'] = 'exact'
                return hit
        query_vector = timed('embed', self.embedder.embed_texts, [query])[0]
        if cache.mode == 'semantic':
            hit = timed('semantic', cache.semantic, key, query_vector)
            if hit is not None:
                event['cache'] = 'semantic'
                return hit
        vector_hits = timed('vector', self.store.search_vector, query_vector,
                            limit=self.candidates_per_side, **filters)
        keyword_hits = timed('keyword', self.store.search_keyword, query,
                             limit=self.candidates_per_side, **filters)
        fused = timed('rrf', rrf_fuse, [vector_hits, keyword_hits])[:self.fused_limit]
        reranked = timed('rerank', self.reranker.rerank, query, fused) if fused else []

        results: list[dict[str, Any]] = []
        for item in reranked[:top]:
            results.append({
                **{name: item.get(name, "") for name in _RESULT_FIELDS},
                "snippet": _snippet_of(item),
                "score": float(item.get("score", 0.0)),
            })
        if cache.mode != 'off':
            cache.put(key, query_vector, results)
        return results
