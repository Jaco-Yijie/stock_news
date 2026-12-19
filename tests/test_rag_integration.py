"""RAG 索引与缓存/刷新链路的集成测试（fake embedder，不触网）。"""
from __future__ import annotations

import pandas as pd

import refresh
from news_store import CacheReadResult, display_to_cache, empty_cache_frame
from rag import embed as em
from rag.index import index_cache_frame, items_from_cache
from rag.store import RagStore


class CountingEmbedder(em.FakeEmbedder):
    def __init__(self):
        super().__init__(dimension=8)
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        return super().embed_texts(texts)


def _sector_news(sector, title, slug, content=None):
    frame = display_to_cache(sector, pd.DataFrame([{
        "标题": title, "原文链接": f"https://example.com/{slug}",
        "新闻内容": content if content is not None else f"{title}正文。",
        "发布时间": "2026-11-16 09:00:00",
    }]), fetched_at="2026-11-16T00:00:00Z")
    return frame


def test_items_from_cache_maps_columns_and_handles_empty():
    frame = pd.concat([
        _sector_news("半导体芯片", "芯片新闻", "a", "正文 A。"),
    ], ignore_index=True)
    items = items_from_cache(frame)
    assert items[0]["title"] == "芯片新闻"
    assert items[0]["content"] == "正文 A。"
    assert items[0]["sector"] == "半导体芯片"
    assert items[0]["link"] == "https://example.com/a"
    assert items[0]["publish_time"]
    assert items_from_cache(empty_cache_frame()) == []


def test_index_cache_frame_is_incremental(tmp_path):
    embedder = CountingEmbedder()
    frame = pd.concat([
        _sector_news("半导体芯片", "芯片新闻", "a"),
        _sector_news("储能", "储能新闻", "b"),
    ], ignore_index=True)
    with RagStore(tmp_path / "rag.sqlite3") as store:
        first = index_cache_frame(frame, store, embedder)
        assert first.added == 2 and store.count_news() == 2

        second = index_cache_frame(frame, store, embedder)
        assert second.added == 0 and second.skipped == 2
        assert embedder.calls == 2  # 第二轮未调用嵌入


def test_incremental_refresh_indexes_new_news(monkeypatch, tmp_path):
    existing = _sector_news("半导体芯片", "旧闻", "old")
    fresh = _sector_news("半导体芯片", "新闻一", "new")
    monkeypatch.setattr(refresh, "read_cache", lambda: CacheReadResult(existing))
    monkeypatch.setattr(refresh, "fetch_refresh_cache", lambda *args, **kwargs: (
        fresh, {}, {},
    ))
    embedder = CountingEmbedder()
    with RagStore(tmp_path / "rag.sqlite3") as store:
        outcome = refresh.run_incremental_refresh(
            ["半导体芯片"], {}, {}, {}, rag_store=store, embedder=embedder
        )
        assert not outcome.read_error
        titles = {r["title"] for r in store.iter_chunks()}
        assert {"旧闻", "新闻一"} <= titles

        # 再跑一次同样的合并：重复链接不重算
        calls_before = embedder.calls
        refresh.run_incremental_refresh(
            ["半导体芯片"], {}, {}, {}, rag_store=store, embedder=embedder
        )
        assert embedder.calls == calls_before


def test_rag_index_failure_does_not_break_refresh(monkeypatch, tmp_path):
    existing = _sector_news("半导体芯片", "旧闻", "old")
    fresh = _sector_news("半导体芯片", "新闻一", "new")
    monkeypatch.setattr(refresh, "read_cache", lambda: CacheReadResult(existing))
    monkeypatch.setattr(refresh, "fetch_refresh_cache", lambda *args, **kwargs: (
        fresh, {}, {},
    ))

    class BrokenEmbedder:
        model_name = "broken"

        def embed_texts(self, texts):
            raise RuntimeError("embed failed")

    with RagStore(tmp_path / "rag.sqlite3") as store:
        outcome = refresh.run_incremental_refresh(
            ["半导体芯片"], {}, {}, {}, rag_store=store, embedder=BrokenEmbedder()
        )
    assert not outcome.read_error
    assert any("RAG 索引更新失败" in w for w in outcome.event_warnings.get("RAG 索引", []))
    assert set(outcome.cache["title"]) == {"旧闻", "新闻一"}


def test_index_cli_builds_from_jsonl_and_is_idempotent(tmp_path, monkeypatch, capsys):
    import json

    from rag import index as rag_index

    monkeypatch.setenv("RAG_EMBEDDER", "fake")
    snapshot = tmp_path / "snap.jsonl"
    rows = [
        {"title": "芯片新闻", "content": "芯片正文。", "sector": "半导体芯片",
         "publish_time": "2026-12-15 10:00:00", "source": "来源", "link": "https://example.com/1"},
        {"title": "储能新闻", "content": "储能正文。", "sector": "储能",
         "publish_time": "2026-12-15 11:00:00", "source": "来源", "link": "https://example.com/2"},
    ]
    snapshot.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    db = tmp_path / "rag.sqlite3"

    assert rag_index.main(["--jsonl", str(snapshot), "--db", str(db)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["added"] == 2 and first["news_total"] == 2

    assert rag_index.main(["--jsonl", str(snapshot), "--db", str(db)]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["added"] == 0 and second["skipped"] == 2


def test_index_saved_cache(tmp_path, monkeypatch):
    from rag import store as storage

    path = tmp_path / "ui.sqlite3"
    monkeypatch.setattr(storage, "RAG_INDEX_PATH", path)
    monkeypatch.delenv("RAG_EMBEDDER", raising=False)
    frame = _sector_news("芯片", "新品", "a")
    assert refresh.index_saved_cache(frame) is None and not path.exists()
    emb = CountingEmbedder()
    monkeypatch.setattr(em, "get_embedder", lambda: emb)
    monkeypatch.setenv("RAG_EMBEDDER", "fake")
    assert refresh.index_saved_cache(frame) is None
    monkeypatch.delenv("RAG_EMBEDDER")
    with RagStore(path) as store:
        version = store.cache_version()
        assert store.count_news() == 1
        assert refresh.index_saved_cache(frame) is None and emb.calls == 1
        assert refresh.index_saved_cache(_sector_news("芯片", "更新", "a")) is None
        assert store.cache_version() != version and emb.calls == 2
    monkeypatch.setattr(storage, "RAG_INDEX_PATH", tmp_path)
    assert "更新失败" in refresh.index_saved_cache(frame)


def test_refresh_controls_save_before_index(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import main

    calls = []
    outcome = refresh.RefreshOutcome(_sector_news("芯片", "新品", "a"), added_count=1)
    for name in ("run_incremental_refresh", "run_full_refresh"):
        monkeypatch.setattr(main, name, lambda *args, **kwargs: outcome)
    monkeypatch.setattr(main, "save_cache", lambda *a, **kw: calls.append("saved"))

    def index(frame):
        calls.append("indexed")
        return "索引暂不可用"

    monkeypatch.setattr(main, "index_saved_cache", index)
    app = AppTest.from_string("""
import streamlit as st
from main import render_data_refresh_controls
st.session_state.cache_version = 0
render_data_refresh_controls(["芯片"], {}, {}, {}, None, False)
""").run()
    for button in (0, 1):
        calls.clear()
        app.button[button].click().run()
        assert not app.exception and app.success and calls == ["saved", "indexed"]
        assert app.warning[0].value == "索引暂不可用"

    def fail(*args, **kwargs):
        raise OSError("写入失败")

    monkeypatch.setattr(main, "save_cache", fail)
    calls.clear()
    app.button[0].click().run()
    assert app.error and not app.success and not calls


def test_citation_prompt_does_not_assume_news_is_from_today():
    import json
    from digest import build_citation_prompt, CITATION_SYSTEM_PROMPT

    source = {"title": "拟增产20%", "snippet": "公司预计明年增产。",
              "publish_time": "2026-12-14"}
    payload = json.loads(build_citation_prompt("芯片", [{"title": "无编号消息"}], [source]))
    assert "news" not in payload
    assert "今天" not in payload["task"]
    assert payload["sources"] == [{"n": 1, **source}]
    assert "snippet 正文" in CITATION_SYSTEM_PROMPT
    assert "预测" in CITATION_SYSTEM_PROMPT and "事件日期" in CITATION_SYSTEM_PROMPT
