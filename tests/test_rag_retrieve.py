"""rag/retrieve.py 测试：向量 + BM25 混合检索、RRF 融合、rerank、过滤。"""
from __future__ import annotations

import pytest

from rag import embed as em
from rag.retrieve import BgeReranker, HybridRetriever, IdentityReranker, rrf_fuse
from rag.store import RagStore


def test_bge_reranker_keeps_title_in_candidate_text(monkeypatch):
    reranker = BgeReranker()

    class FakeEncoder:
        def predict(self, pairs):
            assert pairs == [("查询", "标题\n完整块正文"), ("查询", "原标题\n摘要")]
            return [0.1, 0.9]

    monkeypatch.setattr(reranker, "_model", FakeEncoder())
    candidates = [
        {"id": 1, "text": "标题\n完整块正文", "snippet": "截断摘要"},
        {"id": 2, "title": "原标题", "snippet": "摘要"},
    ]
    assert [row["id"] for row in reranker.rerank("查询", candidates)] == [2, 1]


class RecordingReranker:
    """记录收到的候选，并按给定顺序重排（模拟 bge-reranker）。"""

    def __init__(self, order=None):
        self.order = order
        self.calls: list[list[dict]] = []

    def rerank(self, query, candidates):
        self.calls.append(list(candidates))
        if self.order is None:
            return list(candidates)
        by_id = {c["id"]: c for c in candidates}
        ranked = [by_id[i] for i in self.order if i in by_id]
        ranked += [c for c in candidates if c not in ranked]
        return ranked


def _item(link, title, content, **overrides):
    base = {
        "title": title,
        "content": content,
        "sector": "半导体芯片",
        "publish_time": "2026-12-15 10:00:00",
        "source": "东方财富Choice数据",
        "link": link,
    }
    base.update(overrides)
    return base


@pytest.fixture
def store(tmp_path):
    with RagStore(tmp_path / "rag.sqlite3") as s:
        yield s


def _build(store):
    embedder = em.FakeEmbedder(dimension=16)
    store.index_items([
        _item("https://example.com/a/1", "半导体设备订单增长", "半导体设备公司披露新增订单。", sector="半导体芯片"),
        _item("https://example.com/a/2", "创新药临床进展", "药企临床申请获受理。", sector="创新药"),
        _item("https://example.com/a/3", "黄金价格创新高", "金价创出历史新高。", sector="黄金"),
        _item("https://example.com/a/4", "储能政策发布", "新型储能方案落地。", sector="储能"),
    ], embedder)
    return embedder


# ---------- RRF 融合 ----------

def test_rrf_fuse_combines_rankings_and_rewards_agreement():
    vector = [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}, {"id": 3, "score": 0.1}]
    keyword = [{"id": 2, "score": 1.0}, {"id": 4, "score": 0.5}]

    fused = rrf_fuse([vector, keyword], k=60)

    # id=4 在关键词侧排第 2（1/62），高于只在向量侧排第 3 的 id=3（1/63）
    assert [r["id"] for r in fused] == [2, 1, 4, 3]
    # id=2 两路都命中，分数高于只命中一路的 id=1
    assert fused[0]["score"] > fused[1]["score"]
    assert fused[0]["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0]["sources"] == ["vector", "keyword"]


def test_rrf_fuse_handles_empty_and_dedupes_ids():
    assert rrf_fuse([[], []]) == []
    fused = rrf_fuse([[{"id": 1, "score": 0.5}], []])
    assert len(fused) == 1 and fused[0]["id"] == 1


# ---------- 混合检索 ----------

def test_search_returns_top5_structured_results(store):
    embedder = _build(store)
    retriever = HybridRetriever(store, embedder)

    results = retriever.search("半导体设备 订单", limit=5)

    assert 1 <= len(results) <= 5
    top = results[0]
    assert set(top) >= {"id", "news_key", "title", "snippet", "link", "publish_time",
                        "sector", "source", "score"}
    assert "半导体设备" in top["title"]
    assert top["link"].startswith("https://example.com/a/")
    assert top["snippet"]


def test_search_fuses_vector_and_keyword_with_rerank_to_top5(store):
    embedder = _build(store)
    reranker = RecordingReranker()
    retriever = HybridRetriever(store, embedder, reranker=reranker, candidates_per_side=20,
                                fused_limit=10, limit=5)

    results = retriever.search("半导体设备")

    assert len(reranker.calls) == 1
    fused = reranker.calls[0]
    # 融合候选里同时有向量侧和关键词侧的来源标记
    assert any("vector" in c["sources"] for c in fused)
    assert any("keyword" in c["sources"] for c in fused)
    assert len(results) <= 5
    # 重排后的顺序被尊重
    assert [r["id"] for r in results] == [c["id"] for c in fused][:5]


def test_reranker_can_change_final_order(store):
    embedder = _build(store)
    baseline = HybridRetriever(store, embedder).search("半导体设备")
    assert len(baseline) >= 2
    reversed_ids = [r["id"] for r in reversed(baseline)]
    retriever = HybridRetriever(store, embedder, reranker=RecordingReranker(reversed_ids))

    results = retriever.search("半导体设备")

    assert [r["id"] for r in results] == reversed_ids[:len(results)]


def test_identity_reranker_preserves_order():
    candidates = [{"id": 1, "score": 0.3}, {"id": 2, "score": 0.2}]
    assert IdentityReranker().rerank("q", candidates) == candidates


def test_search_applies_metadata_filters(store):
    embedder = _build(store)
    retriever = HybridRetriever(store, embedder)

    by_sector = retriever.search("临床", sector="创新药")
    assert by_sector and all(r["sector"] == "创新药" for r in by_sector)

    by_date = retriever.search("半导体设备", date_from="2026-12-14")
    assert by_date and all(r["publish_time"] >= "2026-12-14" for r in by_date)

    empty = retriever.search("半导体设备", date_to="2026-12-01")
    assert empty == []


def test_search_empty_query_or_no_hits_returns_empty(store):
    embedder = _build(store)
    retriever = HybridRetriever(store, embedder)
    assert retriever.search("   ") == []

    empty_store = RagStore(store.path.parent / "empty.sqlite3")
    try:
        assert HybridRetriever(empty_store, embedder).search("任何查询") == []
    finally:
        empty_store.close()


def test_search_limit_is_respected(store):
    embedder = _build(store)
    retriever = HybridRetriever(store, embedder)
    results = retriever.search("半导体 创新药 黄金 储能", limit=2)
    assert len(results) == 2


def test_search_result_score_is_rerank_score_or_rrf(store):
    embedder = _build(store)
    retriever = HybridRetriever(store, embedder)
    results = retriever.search("半导体设备")
    assert all(isinstance(r["score"], float) for r in results)
    assert results[0]["score"] >= results[-1]["score"]


def test_keyword_side_supports_short_queries(store):
    embedder = _build(store)
    # 两字查询在 trigram 下无法命中，应退回 LIKE 而不是静默返回空
    hits = store.search_keyword("黄金", limit=5)
    assert any("黄金" in h["title"] for h in hits)


def test_keyword_search_filters_by_sector(store):
    _build(store)
    hits = store.search_keyword("临床", limit=10, sector="创新药")
    assert hits and all(h["sector"] == "创新药" for h in hits)
    assert store.search_keyword("临床", limit=10, sector="黄金") == []
