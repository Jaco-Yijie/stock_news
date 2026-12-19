"""离线验证采集、复核、持久化和推送的失败边界。"""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore, Event
from unittest.mock import Mock

import pandas as pd
import pytest

import classifier
import config_store
import fetcher
import news_store
import notify
import refresh
import refresh_job
import supabase_store
from tools import call_tool


def test_review_failure_keeps_uncertain_match_and_does_not_cache_it():
    news = {"标题": "关税调整"}
    category = "中美关系/制裁"
    match = classifier.classify_news_item(news, category, ["关税"])
    cache = classifier.LLMValidationCache()
    calls = []

    def verify(news, category):
        calls.append(category)
        if len(calls) == 1:
            raise TimeoutError()
        return {"shouldKeep": False, "category": category, "confidence": 1, "reason": "无关"}

    first = classifier.validate_classification_with_llm(news, category, match, verify, cache)
    second = classifier.validate_classification_with_llm(news, category, match, verify, cache)
    assert first.pending_review and first.should_keep
    assert not second.pending_review and not second.should_keep
    assert len(calls) == 2
    ordinary = classifier.classify_news_item({"标题": "光刻机"}, "设备", ["光刻机"])
    assert ordinary.matched and not classifier.should_validate_with_llm("设备", ordinary)


def test_tools_share_one_live_config_per_run(monkeypatch):
    config = {"新板块": {"keywords": ["新关键词"]}}
    load = Mock(return_value=config)
    monkeypatch.setattr(config_store, "load_sectors_config", load)
    fetch = Mock(return_value=fetcher.SectorResult(data=pd.DataFrame()))
    monkeypatch.setattr(fetcher, "fetch_sector_news", fetch)
    with config_store.sector_snapshot():
        assert not call_tool("fetch_sector_news", {"sector": "新板块"}).get("error")
        assert call_tool("classify_news", {"sector": "新板块", "title": "新关键词"})["matched"]
    assert fetch.call_args.kwargs["keywords"] == config["新板块"]
    with config_store.sector_snapshot():
        active = config_store.active_sectors(local_only=True)
        assert config_store.active_sectors() is active
    load.assert_called_once()
    assert not config_store.unknown_event_sectors(
        config_store.default_sectors_config(), config_store.default_events_config()["event_to_sectors"]
    )


def test_incremental_keys_are_scoped_through_merge():
    df = pd.DataFrame([{"标题": "产业事件", "原文链接": "https://example.com/a"}])
    old = news_store.display_to_cache("半导体", df)
    incoming = [old, news_store.display_to_cache("光伏", df)]
    for category in ("甲", "乙"):
        incoming.append(news_store.display_to_cache(
            "", df.assign(event_category=category), news_type="external_event"
        ))
    fresh = news_store.filter_incremental_news(old, pd.concat(incoming, ignore_index=True))
    assert len(fresh) == 3
    merged, _ = news_store.merge_cache(old, fresh)
    assert len(merged) == 4
    assert news_store.filter_incremental_news(merged, fresh).empty


def test_ambiguous_old_key_is_replaced_after_both_new_rows_are_written(monkeypatch):
    a = {"title": "a|b", "keyword": "c"}
    b = {"title": "a", "keyword": "b|c"}
    assert supabase_store.news_row_id(a) != supabase_store.news_row_id(b)
    assert supabase_store.news_row_id({}) == hashlib.sha256(b"|||||").hexdigest()
    store = object.__new__(supabase_store.SupabaseNewsStore)
    calls = []
    monkeypatch.setattr(store, "_request", lambda method, **kw: calls.append((method, kw)))
    store.replace_all([a, b], previous_rows=[a])
    assert [method for method, _ in calls] == ["POST", "DELETE"]
    assert len(calls[0][1]["json_body"]) == 2
    legacy = hashlib.sha256(b"||||a|b|c").hexdigest()
    assert calls[1][1]["params"]["id"] == f"in.({legacy})"


def test_incremental_all_sources_down_vs_empty_success(monkeypatch):
    cache = news_store.empty_cache_frame()
    monkeypatch.setattr(refresh, "read_cache", lambda: news_store.CacheReadResult(cache))
    monkeypatch.setattr(refresh, "fetch_sector_news", Mock(side_effect=TimeoutError()))
    event = fetcher.SectorResult(data=pd.DataFrame(), error="down")
    monkeypatch.setattr(refresh, "fetch_external_event_news", Mock(return_value=event))
    args = (["设备"], {"设备": ["设备"]}, {"甲": ["甲"]}, {})
    result = refresh.run_incremental_refresh(*args)
    assert result.fetch_failed and result.cache is cache
    monkeypatch.setattr(refresh_job, "cache_backend_name", lambda: "local")
    monkeypatch.setattr(refresh_job, "load_llm_verifier_from_env", lambda: (None, None))
    monkeypatch.setattr(refresh_job, "try_load_sectors_config", lambda **kw: (args[1], None))
    monkeypatch.setattr(refresh_job, "try_load_events_config", lambda **kw: (
        {"external_events": args[2], "event_to_sectors": {}}, None))
    monkeypatch.setattr(refresh_job, "save_cache", lambda *a, **kw: pytest.fail("unexpected write"))
    assert refresh_job.main(["--no-notify"]) == 1
    empty = fetcher.SectorResult(data=pd.DataFrame(), warnings=("partial",))
    monkeypatch.setattr(refresh, "fetch_sector_news", Mock(return_value=empty))
    result = refresh.run_incremental_refresh(*args)
    assert not result.fetch_failed and result.counts["failed_groups"] == 1


def test_source_slot_is_held_until_worker_finishes(monkeypatch):
    monkeypatch.setattr(fetcher, "_SOURCE_SLOTS", BoundedSemaphore(1))
    started, release, entered = Event(), Event(), Event()

    def slow():
        started.set()
        release.wait(2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(fetcher._limited_fetch, slow)
        assert started.wait(1)
        second = pool.submit(fetcher._limited_fetch, entered.set)
        assert not entered.wait(0.05)
        release.set()
        first.result()
        second.result()
        assert entered.is_set()


def test_channel_retry_and_legacy_history(monkeypatch, tmp_path):
    monkeypatch.setattr(notify, "DATA_DIR", tmp_path)
    monkeypatch.setattr(notify, "load_supabase_credentials", lambda: None)
    path = tmp_path / "history.json"
    for fn in (notify.load_push_history, notify.save_push_history):
        monkeypatch.setattr(fn, "__defaults__", (path,))
    df = pd.DataFrame({"原文链接": ["old", "new"]})
    notify.save_push_history(notify.hashes_for(df.head(1)))
    a, b = Mock(), Mock()
    a.name, b.name = "A", "B"
    b.send.side_effect = [TimeoutError(), None]
    assert not notify._deliver([a, b], df)
    assert notify._deliver([a, b], df)
    assert notify._deliver([a, b], df)
    assert a.send.call_count == 1 and b.send.call_count == 2
    assert list(a.render.call_args.args[0]["原文链接"]) == ["new"]
    before = path.read_bytes()
    monkeypatch.setattr(notify.os, "replace", Mock(side_effect=OSError()))
    with pytest.raises(OSError):
        notify.save_push_history(["lost"])
    assert path.read_bytes() == before
    path.write_text("{")
    with pytest.raises(notify.PushHistoryUnavailable):
        notify.load_push_history()


def test_pending_review_survives_annotation_and_clears_after_success():
    event = "中美关系/制裁"
    df = pd.DataFrame([{"标题": "关税调整", "原文链接": "https://example.com/a"}])
    results = iter(["bad-json", {"shouldKeep": True, "category": event,
                                "confidence": 1, "reason": "ok"}])

    def verify(*args):
        return next(results)

    cache = classifier.LLMValidationCache()
    pending = fetcher.filter_external_event_news(df, event, ["关税"], verify, cache)
    tagged = fetcher.annotate_external_event_news(pending, event, {event: ["设备"]})
    stored = news_store.display_to_cache("", tagged, news_type="external_event")
    assert stored.iloc[0]["reason"].startswith(fetcher.PENDING_REVIEW)
    checked = fetcher.filter_external_event_news(stored, event, ["关税"], verify, cache)
    assert "设备" in checked.iloc[0]["reason"]
    assert fetcher.PENDING_REVIEW not in checked.iloc[0]["reason"]


def test_same_daily_report_only_retries_unsent_channel(tmp_path, monkeypatch):
    monkeypatch.setattr(notify, "DATA_DIR", tmp_path)
    monkeypatch.setattr(notify, "load_supabase_credentials", lambda: None)
    for fn in (notify.load_push_history, notify.save_push_history):
        monkeypatch.setattr(fn, "__defaults__", (tmp_path / "history.json",))
    a, b = Mock(), Mock()
    a.name, b.name = "A", "B"
    b.send.side_effect = [TimeoutError(), None]
    df = pd.DataFrame({"原文链接": ["daily"]})
    assert not notify._deliver([a, b], df, daily=True)
    assert notify._deliver([a, b], df, daily=True)
    assert a.send.call_count == 1 and b.send.call_count == 2
