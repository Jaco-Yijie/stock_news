"""rag/store.py 测试：增量入库、重复不重算、元数据过滤、向量检索与持久化。"""
from __future__ import annotations

import pytest

from rag import chunk as ch
from rag import embed as em
from rag.store import RagStore


class CountingEmbedder:
    def __init__(self):
        self.inner = em.FakeEmbedder(dimension=8)
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return "counting-fake"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return self.inner.embed_texts(texts)


def _item(link: str, title: str, content: str, **overrides):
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


def test_index_items_chunks_and_stores_metadata(store):
    embedder = CountingEmbedder()
    items = [
        _item("https://example.com/a/1", "芯片量产", "某公司芯片量产。" * 200),
        _item("https://example.com/a/2", "储能政策", "储能政策发布。", sector="储能"),
    ]
    stats = store.index_items(items, embedder)

    assert stats.added == 2 and stats.skipped == 0
    assert stats.chunks > 2
    assert store.count_news() == 2
    assert store.count_chunks() == stats.chunks
    # 每个新闻只嵌入一次，且按批
    assert len(embedder.calls) == 2

    rows = store.iter_chunks()
    first = rows[0]
    assert first["title"] and first["sector"] and first["publish_time"] and first["source"]
    assert first["link"].startswith("https://example.com/a/")
    assert first["news_key"] == ch.normalize_news_key(first["link"])


def test_reindex_same_items_skips_and_does_not_embed_again(store):
    embedder = CountingEmbedder()
    items = [_item("https://example.com/a/1", "芯片量产", "某公司芯片量产。")]
    store.index_items(items, embedder)
    calls_after_first = len(embedder.calls)

    stats = store.index_items(items, embedder)

    assert stats.added == 0 and stats.skipped == 1
    assert len(embedder.calls) == calls_after_first
    assert store.count_news() == 1


def test_changed_content_same_link_is_reindexed(store):
    embedder = CountingEmbedder()
    store.index_items([_item("https://example.com/a/1", "芯片量产", "旧正文。")], embedder)
    old_chunks = store.count_chunks()

    stats = store.index_items(
        [_item("https://example.com/a/1", "芯片量产", "新正文，内容更长。")], embedder
    )

    assert stats.updated == 1 and stats.added == 0
    assert len(embedder.calls) == 2
    assert store.count_news() == 1
    texts = [r["text"] for r in store.iter_chunks()]
    assert any("新正文" in t for t in texts)
    assert not any("旧正文" in t for t in texts)
    assert store.count_chunks() == old_chunks


def test_incremental_index_adds_only_new_items(store):
    embedder = CountingEmbedder()
    store.index_items([_item("https://example.com/a/1", "A", "第一条。")], embedder)

    stats = store.index_items(
        [
            _item("https://example.com/a/1", "A", "第一条。"),
            _item("https://example.com/a/2", "B", "第二条。"),
        ],
        embedder,
    )

    assert stats.added == 1 and stats.skipped == 1
    assert store.count_news() == 2


def test_search_vector_returns_structured_results(store):
    embedder = CountingEmbedder()
    store.index_items(
        [
            _item("https://example.com/a/1", "创新药临床进展", "某药企临床申请获受理。", sector="创新药"),
            _item("https://example.com/a/2", "黄金价格上涨", "金价创出新高。", sector="黄金"),
        ],
        embedder,
    )
    query = em.FakeEmbedder(dimension=8).embed_texts(["创新药 临床"])[0]

    results = store.search_vector(query, limit=5)

    assert len(results) == 2
    top = results[0]
    assert set(top) >= {"id", "news_key", "chunk_index", "title", "snippet", "link",
                        "publish_time", "sector", "source", "score"}
    assert "创新药" in top["title"]
    assert results[0]["score"] >= results[1]["score"]


def test_search_vector_applies_metadata_filters_before_scoring(store):
    embedder = CountingEmbedder()
    store.index_items(
        [
            _item("https://example.com/a/1", "创新药A", "临床。", sector="创新药",
                  publish_time="2026-12-15 10:00:00"),
            _item("https://example.com/a/2", "创新药B", "临床。", sector="创新药",
                  publish_time="2026-12-10 10:00:00"),
            _item("https://example.com/a/3", "黄金C", "金价。", sector="黄金",
                  publish_time="2026-12-15 10:00:00"),
        ],
        embedder,
    )
    query = em.FakeEmbedder(dimension=8).embed_texts(["临床"])[0]

    by_sector = store.search_vector(query, limit=10, sector="创新药")
    assert {r["sector"] for r in by_sector} == {"创新药"}
    assert len(by_sector) == 2

    by_date = store.search_vector(query, limit=10, date_from="2026-12-14")
    assert len(by_date) == 2
    assert all(r["publish_time"] >= "2026-12-14" for r in by_date)

    by_range = store.search_vector(query, limit=10, date_to="2026-12-12")
    assert [r["title"] for r in by_range] == ["创新药B"]


def test_search_vector_empty_store_and_limit(store):
    query = em.FakeEmbedder(dimension=8).embed_texts(["x"])[0]
    assert store.search_vector(query, limit=5) == []
    embedder = CountingEmbedder()
    store.index_items(
        [_item(f"https://example.com/a/{i}", f"新闻{i}", f"正文{i}。") for i in range(5)],
        embedder,
    )
    assert len(store.search_vector(query, limit=2)) == 2


def test_store_persists_across_reopen(tmp_path):
    path = tmp_path / "rag.sqlite3"
    embedder = CountingEmbedder()
    with RagStore(path) as s:
        s.index_items([_item("https://example.com/a/1", "芯片", "正文。")], embedder)

    with RagStore(path) as s:
        assert s.count_news() == 1
        stats = s.index_items([_item("https://example.com/a/1", "芯片", "正文。")], embedder)
        assert stats.skipped == 1


def test_dimension_mismatch_raises(store):
    store.index_items(
        [_item("https://example.com/a/1", "芯片", "正文。")], em.FakeEmbedder(dimension=8)
    )
    with pytest.raises(ValueError, match="维度"):
        store.index_items(
            [_item("https://example.com/a/2", "芯片", "正文。")], em.FakeEmbedder(dimension=4)
        )
    assert store.count_news() == 1


def test_embedder_failure_leaves_store_unchanged(store):
    class BrokenEmbedder:
        model_name = "broken"

        def embed_texts(self, texts):
            raise RuntimeError("embed failed")

    with pytest.raises(RuntimeError, match="embed failed"):
        store.index_items([_item("https://example.com/a/1", "芯片", "正文。")], BrokenEmbedder())
    assert store.count_news() == 0
    assert store.count_chunks() == 0
