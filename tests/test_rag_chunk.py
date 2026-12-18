"""rag/chunk.py 测试：切分边界、重叠、标题前缀与元数据。"""
from __future__ import annotations

import pytest

from rag import chunk as ch


def _item(content: str, **overrides):
    base = {
        "title": "某公司发布新一代AI芯片",
        "content": content,
        "sector": "半导体芯片",
        "publish_time": "2026-12-15 10:00:00",
        "source": "东方财富Choice数据",
        "link": "https://example.com/a/123?utm=1",
    }
    base.update(overrides)
    return base


def test_short_article_yields_single_chunk_with_metadata():
    item = _item("公司公告称新一代芯片已流片。预计明年量产。")
    chunks = ch.chunk_news(item)

    assert len(chunks) == 1
    c = chunks[0]
    assert c["chunk_index"] == 0
    assert c["text"].startswith("某公司发布新一代AI芯片")
    assert "公司公告称新一代芯片已流片。" in c["text"]
    assert c["title"] == "某公司发布新一代AI芯片"
    assert c["sector"] == "半导体芯片"
    assert c["publish_time"] == "2026-12-15 10:00:00"
    assert c["source"] == "东方财富Choice数据"
    assert c["link"] == "https://example.com/a/123?utm=1"
    assert c["news_key"] == ch.normalize_news_key("https://example.com/a/123?utm=1")


def test_long_article_chunks_within_size_bounds_and_overlap():
    sentence = "半导体设备板块震荡拉升，多家公司披露订单进展。"
    content = sentence * 60  # 1200+ 字
    chunks = ch.chunk_news(_item(content), max_chars=500, min_chars=300, overlap=80)

    assert len(chunks) >= 3
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    for i, c in enumerate(chunks):
        body = c["text"].split("\n", 1)[1]
        assert len(body) <= 500
        if i < len(chunks) - 1:
            assert len(body) >= 300
    # 相邻块共享重叠片段
    first_body = chunks[0]["text"].split("\n", 1)[1]
    second_body = chunks[1]["text"].split("\n", 1)[1]
    assert first_body[-40:] in second_body


def test_chunks_split_on_sentence_boundaries():
    sentences = ["第一句话内容比较短。", "第二句话也很短！", "第三句话问个问题？"] * 20
    content = "".join(sentences)
    chunks = ch.chunk_news(_item(content), max_chars=500, min_chars=300, overlap=60)

    assert len(chunks) > 1
    for c in chunks:
        body = c["text"].split("\n", 1)[1]
        assert body.endswith(("。", "！", "？", "；", "…"))
        # 不应从句子中间切断
        assert body.startswith(("第一句话", "第二句话", "第三句话"))


def test_overlong_single_sentence_is_hard_split():
    content = "甲" * 1200
    chunks = ch.chunk_news(_item(content), max_chars=500, min_chars=300, overlap=80)

    assert len(chunks) >= 3
    for c in chunks:
        body = c["text"].split("\n", 1)[1]
        assert 0 < len(body) <= 500
    # 硬切也必须保留重叠
    assert chunks[0]["text"].split("\n", 1)[1][-80:] == chunks[1]["text"].split("\n", 1)[1][:80]


def test_title_is_prefixed_to_every_chunk():
    content = "内容。" * 400
    chunks = ch.chunk_news(_item(content), max_chars=500, min_chars=300, overlap=50)
    assert len(chunks) > 1
    for c in chunks:
        assert c["text"].startswith("某公司发布新一代AI芯片\n")


def test_accepts_chinese_field_names():
    item = {
        "标题": "芯片新闻",
        "新闻内容": "这是正文。",
        "发布时间": "2026-12-15 10:00:00",
        "原文链接": "https://example.com/b/1",
        "source": "来源",
        "sector": "半导体芯片",
    }
    chunks = ch.chunk_news(item)
    assert len(chunks) == 1
    assert chunks[0]["text"].startswith("芯片新闻\n")
    assert chunks[0]["news_key"] == ch.normalize_news_key("https://example.com/b/1")


def test_empty_content_uses_title_only_and_blank_item_yields_nothing():
    chunks = ch.chunk_news(_item(""))
    assert len(chunks) == 1 and chunks[0]["text"] == "某公司发布新一代AI芯片"

    assert ch.chunk_news({"title": "", "content": ""}) == []
    assert ch.chunk_news({"title": "   ", "content": "  "}) == []


def test_invalid_chunk_params_raise():
    with pytest.raises(ValueError):
        ch.chunk_news(_item("x"), max_chars=100, overlap=80)
    with pytest.raises(ValueError):
        ch.chunk_news(_item("x"), max_chars=500, overlap=200)


def test_normalize_news_key_is_stable_and_link_based():
    a = ch.normalize_news_key("https://Example.com/a/123/?utm=1")
    b = ch.normalize_news_key("https://example.com/a/123")
    assert a == b
    assert a.startswith("http")
    assert ch.normalize_news_key("https://example.com/a/999") != a

    # 无链接时退回标题哈希，稳定且非空
    t1 = ch.normalize_news_key("", "标题 A")
    t2 = ch.normalize_news_key("", " 标题 A ")
    assert t1 == t2 and t1.startswith("title:")
    assert ch.normalize_news_key("", "标题 B") != t1
    assert ch.normalize_news_key("", "") == ""
