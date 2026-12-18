"""tools/search_news.py 与日报引用（Phase 3）测试。"""
from __future__ import annotations

import json

import pytest

from agent import prompts
from tools import search_news as sn
from tools import TOOL_BY_NAME
from tools.schemas import ComposeDigestInput, SearchNewsInput


class FakeRetriever:
    def __init__(self, hits=None, error=None):
        self.hits = hits or []
        self.error = error
        self.calls: list[dict] = []

    def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        if self.error:
            raise self.error
        return list(self.hits)


@pytest.fixture
def retriever():
    fake = FakeRetriever(hits=[{
        "id": 1, "news_key": "https://example.com/a", "chunk_index": 0,
        "title": "某公司固态电池量产", "snippet": "公司披露量产进度。",
        "link": "https://example.com/a", "publish_time": "2026-12-15 10:00:00",
        "sector": "新能源汽车", "source": "来源", "score": 0.03,
    }])
    sn.set_retriever(fake)
    try:
        yield fake
    finally:
        sn.set_retriever(None)


def test_registered_and_schema_defaults():
    assert "search_news" in TOOL_BY_NAME
    schema = SearchNewsInput.model_json_schema()
    assert set(schema["properties"]) >= {"query", "sector", "date_from", "date_to", "limit"}
    assert SearchNewsInput(query="x").limit == 5


def test_search_news_returns_structured_items(retriever):
    out = sn.search_news(SearchNewsInput(query="固态电池", sector="新能源汽车", limit=3))

    assert out["error"] is None and out["count"] == 1
    item = out["items"][0]
    assert set(item) >= {"title", "snippet", "link", "publish_time", "sector", "source", "news_key"}
    assert item["link"] == "https://example.com/a"
    assert retriever.calls[0] == {
        "query": "固态电池", "sector": "新能源汽车", "date_from": None,
        "date_to": None, "limit": 3,
    }


def test_empty_query_returns_error_without_calling_retriever(retriever):
    out = sn.search_news(SearchNewsInput(query="   "))
    assert out["count"] == 0 and out["error"] == "query 为空"
    assert retriever.calls == []


def test_retriever_exception_becomes_error_field():
    sn.set_retriever(FakeRetriever(error=RuntimeError("index broken")))
    try:
        out = sn.search_news(SearchNewsInput(query="芯片"))
    finally:
        sn.set_retriever(None)
    assert out["items"] == [] and out["count"] == 0
    assert "RuntimeError" in out["error"] and "index broken" in out["error"]


def test_request_validation_rejects_bad_limit():
    with pytest.raises(Exception):
        SearchNewsInput(query="x", limit=99)


# ---------- 日报引用 ----------

class FakeCompleter:
    def __init__(self, reply="板块整体偏利好[1]，订单增长[2]。"):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return self.reply


SAMPLE_ROWS = [
    {"标题": "某公司固态电池量产", "发布时间": "2026-12-15 10:00", "新闻内容": "公司披露量产进度。"},
]
SNIPPETS = [
    {"title": "某公司固态电池量产", "snippet": "公司披露量产进度。", "link": "https://example.com/a",
     "news_key": "https://example.com/a", "publish_time": "2026-12-15 10:00:00", "sector": "新能源汽车"},
    {"title": "另一条新闻", "snippet": "另一段。", "link": "https://example.com/b",
     "news_key": "https://example.com/b", "publish_time": "2026-12-15 09:00:00", "sector": "新能源汽车"},
]


def test_compose_digest_with_snippets_returns_citations():
    from tools import digest as digest_tool

    completer = FakeCompleter("板块整体偏利好[1]，订单增长。")
    digest_tool.set_llm_verifier(completer)
    try:
        out = digest_tool.compose_digest(ComposeDigestInput(
            sector="新能源汽车", items=SAMPLE_ROWS, snippets=SNIPPETS,
        ))
    finally:
        digest_tool.set_llm_verifier(None)

    assert out["error"] is None
    assert out["citations"] == [{
        "index": 1, "title": "某公司固态电池量产", "link": "https://example.com/a",
        "news_key": "https://example.com/a", "publish_time": "2026-12-15 10:00:00",
        "sector": "新能源汽车",
    }]
    system, user = completer.calls[0]
    assert "标注来源" in system or "[n]" in system or "编号" in system
    payload = json.loads(user)
    assert payload["sources"][0]["n"] == 1 and payload["sources"][0]["title"] == "某公司固态电池量产"


def test_compose_digest_without_snippets_keeps_old_behavior():
    from tools import digest as digest_tool

    completer = FakeCompleter("日报内容")
    digest_tool.set_llm_verifier(completer)
    try:
        out = digest_tool.compose_digest(ComposeDigestInput(sector="新能源汽车", items=SAMPLE_ROWS))
    finally:
        digest_tool.set_llm_verifier(None)

    assert out["digest"] == "日报内容" and out["citations"] == []
    assert "[n]" not in completer.calls[0][0]


def test_extract_citations_drops_invalid_and_duplicate_numbers():
    from digest import extract_citations

    text = "利好[1]。[1] 再看[9]与[0]。"
    citations = extract_citations(text, SNIPPETS)
    assert [c["index"] for c in citations] == [1]


def test_prompts_mention_search_news_rule():
    assert "search_news" in prompts.EXECUTOR_SYSTEM_PROMPT
    assert "保留" in prompts.CRITIC_SYSTEM_PROMPT
