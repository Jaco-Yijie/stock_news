"""抓取编排逻辑：被 Streamlit 页面和后台定时任务共用，不依赖 Streamlit。"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from classifier import LLMVerifier
from fetcher import fetch_external_event_news, fetch_sector_news
from news_store import (
    combine_cache_frames,
    deduplicate_cache,
    display_to_cache,
    filter_incremental_news,
    merge_cache,
    read_cache,
    refilter_external_event_cache,
)
from time_utils import UTC8, now_utc8_naive, utc_now_iso


# 板块/事件类别层面的抓取并发数；每个板块内部的关键词还有一层并发，
# 实际源请求还受 fetcher 的进程级并发限制。
MAX_GROUP_FETCH_WORKERS = 3


@dataclass
class RefreshOutcome:
    cache: pd.DataFrame
    added_count: int = 0
    sector_warnings: dict[str, list[str]] = field(default_factory=dict)
    event_warnings: dict[str, list[str]] = field(default_factory=dict)
    fetch_failed: bool = False
    read_error: str | None = None
    base_cache: pd.DataFrame | None = None
    counts: dict[str, int] = field(default_factory=dict)


def fetch_selected_sector_cache(
    selected_sectors: list[str],
    sectors_config: dict[str, Any],
    llm_verifier: LLMVerifier | None = None,
    failures: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    fetched_frames: list[pd.DataFrame] = []
    warnings_by_sector: dict[str, list[str]] = {}
    fetched_at = utc_now_iso()
    if not selected_sectors:
        return combine_cache_frames(fetched_frames), warnings_by_sector

    max_workers = min(MAX_GROUP_FETCH_WORKERS, len(selected_sectors))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            sector: executor.submit(
                fetch_sector_news,
                sector,
                sectors_config[sector],
                llm_verifier=llm_verifier,
            )
            for sector in selected_sectors
        }
        for sector, future in futures.items():
            sector_warnings: list[str] = []
            try:
                result = future.result()
            except Exception as exc:
                if failures is not None:
                    failures.append(sector)
                warnings_by_sector[sector] = [f"{sector} 抓取失败：{exc}"]
                continue

            if result.error:
                if failures is not None:
                    failures.append(sector)
                sector_warnings.append(result.error)
            if result.warnings:
                sector_warnings.extend(result.warnings)
            if sector_warnings:
                warnings_by_sector[sector] = sector_warnings

            if not result.data.empty:
                fetched_frames.append(
                    display_to_cache(sector, result.data, fetched_at=fetched_at)
                )

    return combine_cache_frames(fetched_frames), warnings_by_sector


def fetch_external_event_cache(
    external_events: dict[str, list[Any]],
    event_to_sectors: dict[str, list[str]],
    llm_verifier: LLMVerifier | None = None,
    failures: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    fetched_frames: list[pd.DataFrame] = []
    warnings_by_event: dict[str, list[str]] = {}
    fetched_at = utc_now_iso()
    if not external_events:
        return combine_cache_frames(fetched_frames), warnings_by_event

    max_workers = min(MAX_GROUP_FETCH_WORKERS, len(external_events))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            event_category: executor.submit(
                fetch_external_event_news,
                event_category,
                keywords,
                event_to_sectors=event_to_sectors,
                llm_verifier=llm_verifier,
            )
            for event_category, keywords in external_events.items()
        }
        for event_category, future in futures.items():
            event_warnings: list[str] = []
            try:
                result = future.result()
            except Exception as exc:
                if failures is not None:
                    failures.append(event_category)
                warnings_by_event[event_category] = [f"{event_category} 抓取失败：{exc}"]
                continue

            if result.error:
                if failures is not None:
                    failures.append(event_category)
                event_warnings.append(result.error)
            if result.warnings:
                event_warnings.extend(result.warnings)
            if event_warnings:
                warnings_by_event[event_category] = event_warnings

            if not result.data.empty:
                fetched_frames.append(
                    display_to_cache(
                        "",
                        result.data,
                        fetched_at=fetched_at,
                        news_type="external_event",
                    )
                )

    return combine_cache_frames(fetched_frames), warnings_by_event


def fetch_refresh_cache(
    selected_sectors: list[str],
    sectors_config: dict[str, Any],
    external_events: dict[str, list[Any]],
    event_to_sectors: dict[str, list[str]],
    llm_verifier: LLMVerifier | None = None,
    failures: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, list[str]]]:
    fetched_frames: list[pd.DataFrame] = []
    sector_warnings: dict[str, list[str]] = {}

    if selected_sectors:
        sector_cache, sector_warnings = fetch_selected_sector_cache(
            selected_sectors,
            sectors_config,
            llm_verifier=llm_verifier, failures=failures,
        )
        if not sector_cache.empty:
            fetched_frames.append(sector_cache)

    external_cache, external_warnings = fetch_external_event_cache(
        external_events,
        event_to_sectors,
        llm_verifier=llm_verifier, failures=failures,
    )
    if not external_cache.empty:
        fetched_frames.append(external_cache)

    return combine_cache_frames(fetched_frames), sector_warnings, external_warnings


def index_saved_cache(cache: pd.DataFrame) -> str | None:
    """仅在主缓存保存成功后调用，已建库或显式配置嵌入器时增量更新。"""
    try:
        from rag.embed import get_embedder
        from rag.index import index_cache_frame
        from rag.store import RAG_INDEX_PATH, RagStore

        if cache.empty or (not RAG_INDEX_PATH.exists() and not os.getenv("RAG_EMBEDDER")):
            return None
        with RagStore(RAG_INDEX_PATH) as store:
            index_cache_frame(cache, store, get_embedder())
    except Exception as exc:
        return (f"新闻已保存，RAG 索引更新失败（{type(exc).__name__}）。"
                "请检查模型和目录权限，修复后重新刷新或按 README 从缓存建库。")
    return None


def _index_cache_for_rag(
    cache: pd.DataFrame,
    rag_store: Any,
    embedder: Any,
    warnings_by_event: dict[str, list[str]],
) -> None:
    """合并缓存后增量入库 RAG 索引；失败只告警，不影响刷新主流程。"""
    if rag_store is None or embedder is None:
        return
    try:
        from rag.index import index_cache_frame

        index_cache_frame(cache, rag_store, embedder)
    except Exception as exc:  # noqa: BLE001 - 索引是旁路，不能拖垮抓取
        warnings_by_event.setdefault("RAG 索引", []).append(
            f"RAG 索引更新失败：{type(exc).__name__}: {exc}"
        )


def run_incremental_refresh(
    selected_sectors: list[str],
    sectors_config: dict[str, Any],
    external_events: dict[str, list[Any]],
    event_to_sectors: dict[str, list[str]],
    llm_verifier: LLMVerifier | None = None,
    *,
    rag_store: Any = None,
    embedder: Any = None,
) -> RefreshOutcome:
    existing_result = read_cache()
    if existing_result.error:
        # 读不到已有缓存时继续增量合并会把缓存当成空的，
        # 保存后可能误删历史数据，必须中止。
        return RefreshOutcome(
            cache=existing_result.data,
            read_error=existing_result.error,
        )
    existing_cache, cache_refilter_warnings = refilter_external_event_cache(
        existing_result.data,
        external_events,
        sectors_config=sectors_config,
        llm_verifier=llm_verifier,
    )
    if any("重过滤失败" in warning for warning in cache_refilter_warnings):
        return RefreshOutcome(
            cache=existing_result.data, read_error="旧缓存重过滤失败",
            event_warnings={"缓存重过滤": list(cache_refilter_warnings)},
        )
    failures: list[str] = []
    fetched_cache, warnings_by_sector, warnings_by_event = fetch_refresh_cache(
        selected_sectors,
        sectors_config,
        external_events,
        event_to_sectors,
        llm_verifier=llm_verifier,
        failures=failures,
    )
    if failures and len(failures) == len(selected_sectors) + len(external_events):
        return RefreshOutcome(
            cache=existing_result.data, fetch_failed=True,
            sector_warnings=warnings_by_sector, event_warnings=warnings_by_event,
        )
    incremental_cache = filter_incremental_news(existing_cache, fetched_cache)
    merged_cache, _ = merge_cache(existing_cache, incremental_cache)
    before_refilter = len(merged_cache)
    merged_cache, merge_refilter_warnings = refilter_external_event_cache(
        merged_cache,
        external_events,
        sectors_config=sectors_config,
        llm_verifier=llm_verifier,
    )
    if any("重过滤失败" in warning for warning in merge_refilter_warnings):
        return RefreshOutcome(
            cache=existing_result.data, read_error="合并缓存重过滤失败",
            sector_warnings=warnings_by_sector,
            event_warnings={**warnings_by_event, "缓存重过滤": list(merge_refilter_warnings)},
        )
    added_count = max(len(merged_cache) - len(existing_cache), 0)
    cache_warnings = [*cache_refilter_warnings, *merge_refilter_warnings]
    if cache_warnings:
        warnings_by_event.setdefault("缓存重过滤", []).extend(cache_warnings)
    _index_cache_for_rag(merged_cache, rag_store, embedder, warnings_by_event)

    return RefreshOutcome(
        cache=merged_cache,
        added_count=added_count,
        counts={
            "previous": len(existing_result.data), "after_refilter": len(existing_cache),
            "fetched": len(fetched_cache), "new": len(incremental_cache),
            "seen": len(fetched_cache) - len(incremental_cache),
            "merged": before_refilter, "final": len(merged_cache),
            "failed_groups": len(failures),
        },
        sector_warnings=warnings_by_sector,
        event_warnings=warnings_by_event,
        base_cache=existing_result.data,
    )


def run_full_refresh(
    selected_sectors: list[str],
    sectors_config: dict[str, Any],
    external_events: dict[str, list[Any]],
    event_to_sectors: dict[str, list[str]],
    llm_verifier: LLMVerifier | None = None,
    *,
    preserve_unselected: bool = False,
    rag_store: Any = None,
    embedder: Any = None,
) -> RefreshOutcome:
    fetched_cache, warnings_by_sector, warnings_by_event = fetch_refresh_cache(
        selected_sectors,
        sectors_config,
        external_events,
        event_to_sectors,
        llm_verifier=llm_verifier,
    )
    if fetched_cache.empty:
        return RefreshOutcome(
            cache=fetched_cache,
            sector_warnings=warnings_by_sector,
            event_warnings=warnings_by_event,
            fetch_failed=True,
        )

    rebuilt_cache = deduplicate_cache(fetched_cache)
    deduped_count = len(rebuilt_cache)
    rebuilt_cache, cache_refilter_warnings = refilter_external_event_cache(
        rebuilt_cache,
        external_events,
        sectors_config=sectors_config,
        llm_verifier=llm_verifier,
    )
    if cache_refilter_warnings:
        warnings_by_event.setdefault("缓存重过滤", []).extend(cache_refilter_warnings)
    if rebuilt_cache.empty or any("重过滤失败" in warning for warning in cache_refilter_warnings):
        return RefreshOutcome(
            cache=rebuilt_cache, sector_warnings=warnings_by_sector,
            event_warnings=warnings_by_event, fetch_failed=True,
        )

    existing = read_cache()
    if existing.error:
        return RefreshOutcome(cache=existing.data, read_error=existing.error)

    sector_keep = existing.data["sector"].isin(warnings_by_sector)
    event_keep = existing.data["event_category"].isin(warnings_by_event)
    if preserve_unselected:
        sector_keep |= ~existing.data["sector"].isin(selected_sectors)
        event_keep |= ~existing.data["event_category"].isin(external_events)
    external_mask = existing.data["news_type"].eq("external_event")
    retained = existing.data[(external_mask & event_keep) | (~external_mask & sector_keep)]
    combined, _ = merge_cache(retained, rebuilt_cache)
    _index_cache_for_rag(combined, rag_store, embedder, warnings_by_event)

    return RefreshOutcome(
        cache=combined,
        added_count=len(rebuilt_cache),
        sector_warnings=warnings_by_sector,
        event_warnings=warnings_by_event,
        base_cache=existing.data,
        counts={"fetched": len(fetched_cache), "deduped": deduped_count,
                "previous": len(existing.data), "rebuilt": len(rebuilt_cache),
                "retained": len(retained), "final": len(combined)},
    )


def prune_old_cache(cache_df: pd.DataFrame, retention_days: int) -> pd.DataFrame:
    """清理超过保留期的旧新闻，避免缓存无限膨胀。

    以发布时间为准；发布时间无法解析时退回抓取时间；两者都无法解析则保留。
    """
    if retention_days <= 0 or cache_df.empty:
        return cache_df

    cutoff = pd.Timestamp(now_utc8_naive()) - pd.Timedelta(days=retention_days)
    publish_times = pd.to_datetime(cache_df["publish_time"], errors="coerce")
    fetched_times = pd.to_datetime(
        cache_df["fetched_at"], errors="coerce", utc=True
    ).dt.tz_convert(UTC8).dt.tz_localize(None)

    keep_mask = (
        publish_times.ge(cutoff)
        | (publish_times.isna() & fetched_times.ge(cutoff))
        | (publish_times.isna() & fetched_times.isna())
    )
    return cache_df[keep_mask].reset_index(drop=True)
