from __future__ import annotations

import pandas as pd

import refresh
from news_store import deduplicate_cache, filter_incremental_news
from refresh import prune_old_cache


def _cache_row(
    link: str,
    publish_time: str,
    sector: str = "半导体芯片",
    news_type: str = "sector_news",
    event_category: str = "",
) -> dict:
    return {
        "news_type": news_type,
        "sector": sector,
        "title": f"新闻 {link}",
        "source": "测试",
        "publish_time": publish_time,
        "link": link,
        "keyword": "芯片",
        "content": "",
        "event_category": event_category,
        "related_sectors": "",
        "reason": "",
        "fetched_at": "2026-07-05T00:00:00Z",
    }


def test_incremental_keeps_out_of_order_news() -> None:
    """上游返回乱序时，发布时间早于缓存最新时间的新链接也不能漏。"""
    existing = pd.DataFrame([_cache_row("http://e.com/new", "2026-07-05 10:00:00")])
    fetched = pd.DataFrame(
        [
            _cache_row("http://e.com/new", "2026-07-05 10:00:00"),
            _cache_row("http://e.com/older-but-unseen", "2026-07-05 08:00:00"),
        ]
    )
    result = filter_incremental_news(existing, fetched)
    assert list(result["link"]) == ["http://e.com/older-but-unseen"]


def test_incremental_dedupes_by_normalized_link() -> None:
    existing = pd.DataFrame([_cache_row("http://e.com/a/", "2026-07-05 10:00:00")])
    fetched = pd.DataFrame(
        [_cache_row("http://e.com/a?from=share", "2026-07-05 11:00:00")]
    )
    result = filter_incremental_news(existing, fetched)
    assert result.empty


def test_incremental_keeps_rows_without_link_for_later_dedup() -> None:
    existing = pd.DataFrame([_cache_row("http://e.com/a", "2026-07-05 10:00:00")])
    fetched = pd.DataFrame([_cache_row("", "2026-07-05 11:00:00")])
    result = filter_incremental_news(existing, fetched)
    assert len(result) == 1


def test_dedup_preserves_fetch_timestamp_for_retention_fallback(monkeypatch) -> None:
    record = _cache_row("https://e.com/old", "")
    cache = deduplicate_cache(pd.DataFrame([record, record]))
    assert cache["fetched_at"].tolist() == [record["fetched_at"]]
    monkeypatch.setattr(refresh, "now_utc8_naive", lambda: pd.Timestamp("2026-08-04 07:59"))
    assert len(prune_old_cache(cache, retention_days=30)) == 1
    monkeypatch.setattr(refresh, "now_utc8_naive", lambda: pd.Timestamp("2026-08-04 08:01"))
    assert prune_old_cache(cache, retention_days=30).empty


if __name__ == "__main__":
    test_incremental_keeps_out_of_order_news()
    test_incremental_dedupes_by_normalized_link()
    test_incremental_keeps_rows_without_link_for_later_dedup()
    print("test_news_store.py: ok")


# ---------- 跨板块增量判重 ----------
# 缺陷：filter_incremental_news 用"全库链接集合"判重，而 deduplicate_cache 是
# 按板块分组的。同一篇稿子（AI 芯片既属人工智能也属半导体芯片）先在 A 板块
# 落库后，B 板块做增量时会被判成旧闻，从此再也进不了 B 板块的日报。
# 判重键必须与去重分组口径一致：(news_type, sector, event_category, link)。

def test_incremental_keeps_news_already_cached_in_another_sector() -> None:
    existing = pd.DataFrame(
        [_cache_row("http://e.com/ai-chip", "2026-07-05 10:00:00", sector="半导体芯片")]
    )
    fetched = pd.DataFrame(
        [_cache_row("http://e.com/ai-chip", "2026-07-05 10:00:00", sector="人工智能")]
    )
    result = filter_incremental_news(existing, fetched)
    assert list(result["link"]) == ["http://e.com/ai-chip"]


def test_incremental_still_drops_seen_link_within_same_sector() -> None:
    existing = pd.DataFrame(
        [_cache_row("http://e.com/a/", "2026-07-05 10:00:00", sector="人工智能")]
    )
    fetched = pd.DataFrame(
        [_cache_row("http://e.com/a?from=share", "2026-07-05 11:00:00", sector="人工智能")]
    )
    assert filter_incremental_news(existing, fetched).empty


def test_incremental_compares_sectors_independently() -> None:
    """一次抓取里同时含两个板块：已入库的那个剔除，未入库的那个保留。"""
    existing = pd.DataFrame(
        [_cache_row("http://e.com/a", "2026-07-05 10:00:00", sector="人工智能")]
    )
    fetched = pd.DataFrame(
        [
            _cache_row("http://e.com/a", "2026-07-05 10:00:00", sector="人工智能"),
            _cache_row("http://e.com/a", "2026-07-05 10:00:00", sector="半导体芯片"),
        ]
    )
    result = filter_incremental_news(existing, fetched)
    assert list(result["sector"]) == ["半导体芯片"]


def test_incremental_keeps_external_event_link_from_other_category() -> None:
    """外部事件按事件类别分组去重，同一链接出现在另一类事件里不算旧闻。"""
    existing = pd.DataFrame([
        _cache_row("http://e.com/macro", "2026-07-05 10:00:00", sector="",
                   news_type="external_event", event_category="油价能源"),
    ])
    fetched = pd.DataFrame([
        _cache_row("http://e.com/macro", "2026-07-05 10:00:00", sector="",
                   news_type="external_event", event_category="美联储"),
    ])
    result = filter_incremental_news(existing, fetched)
    assert list(result["event_category"]) == ["美联储"]
    saved = deduplicate_cache(pd.concat([existing, result], ignore_index=True))
    assert set(saved["event_category"]) == {"油价能源", "美联储"}


def test_incremental_falls_back_to_link_only_without_sector() -> None:
    """抓取侧没标板块时（工具层旧调用）退化为全库链接判重，避免重复推送。"""
    existing = pd.DataFrame(
        [_cache_row("http://e.com/a", "2026-07-05 10:00:00", sector="半导体芯片")]
    )
    fetched = pd.DataFrame([_cache_row("http://e.com/a", "2026-07-05 10:00:00", sector="")])
    assert filter_incremental_news(existing, fetched).empty
