from __future__ import annotations

import logging

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

import pandas as pd

from classifier import LLMValidationCache, LLMVerifier
from fetcher import (
    _normalize_link_for_dedupe,
    filter_log,
    news_fingerprint,
    deduplicate_news,
    filter_external_event_news,
    high_risk_sector_rules,
)
from paths import DATA_DIR
from supabase_store import SupabaseNewsStore, load_supabase_credentials
from time_utils import utc_now_iso


CACHE_PATH = DATA_DIR / "news_cache.csv"
CACHE_COLUMNS = [
    "news_type",
    "sector",
    "title",
    "source",
    "publish_time",
    "link",
    "keyword",
    "content",
    "event_category",
    "related_sectors",
    "reason",
    "fetched_at",
]
DISPLAY_COLUMNS = [
    "news_type",
    "sector",
    "标题",
    "来源媒体",
    "发布时间",
    "原文链接",
    "匹配关键词",
    "新闻内容",
    "event_category",
    "related_sectors",
    "reason",
]


@dataclass(frozen=True)
class CacheReadResult:
    data: pd.DataFrame
    error: str | None = None


def empty_cache_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=CACHE_COLUMNS)


def empty_display_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=DISPLAY_COLUMNS)


def _normalize_cache_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return empty_cache_frame()

    normalized = df.copy()
    for column in CACHE_COLUMNS:
        if column not in normalized.columns:
            normalized[column] = ""

    normalized = normalized[CACHE_COLUMNS]
    for column in CACHE_COLUMNS:
        normalized[column] = normalized[column].fillna("").astype(str)
    normalized["news_type"] = normalized["news_type"].replace("", "sector_news")

    return normalized.reset_index(drop=True)


def get_supabase_store() -> SupabaseNewsStore | None:
    credentials = load_supabase_credentials()
    if credentials is None:
        return None
    return SupabaseNewsStore(credentials[0], credentials[1])


def cache_backend_name() -> str:
    return "Supabase" if load_supabase_credentials() is not None else "本地文件"


def cache_fingerprint(path: Path = CACHE_PATH) -> str:
    """缓存数据的轻量指纹：数据有更新时指纹变化，用于自动失效展示缓存。"""
    store = get_supabase_store()
    if store is not None:
        try:
            return f"supabase:{store.latest_fetched_at()}"
        except Exception:
            return "supabase:unavailable"
    if not path.exists():
        return "local:missing"
    stat = path.stat()
    return f"local:{stat.st_mtime_ns}:{stat.st_size}"


def read_cache(path: Path = CACHE_PATH) -> CacheReadResult:
    store = get_supabase_store()
    if store is not None:
        try:
            rows = store.fetch_all()
        except Exception as exc:
            return CacheReadResult(
                data=empty_cache_frame(),
                error=f"读取 Supabase 缓存失败：{exc}",
            )
        if not rows:
            return CacheReadResult(data=empty_cache_frame())
        return CacheReadResult(data=_normalize_cache_frame(pd.DataFrame(rows)))

    if not path.exists() or path.stat().st_size == 0:
        return CacheReadResult(data=empty_cache_frame())

    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as exc:
        return CacheReadResult(
            data=empty_cache_frame(),
            error=f"读取本地缓存失败：{type(exc).__name__}",
        )

    return CacheReadResult(data=_normalize_cache_frame(df))


def save_cache(
    df: pd.DataFrame, path: Path = CACHE_PATH, *, base_cache: pd.DataFrame | None = None
) -> None:
    normalized = _normalize_cache_frame(df)

    store = get_supabase_store()
    if store is not None:
        previous_rows = (
            _normalize_cache_frame(base_cache).to_dict("records") if base_cache is not None else None
        )
        store.replace_all(normalized.to_dict("records"), previous_rows=previous_rows)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        tmp_path = Path(handle.name)
    try:
        normalized.to_csv(tmp_path, index=False)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def clear_cache(path: Path = CACHE_PATH) -> None:
    store = get_supabase_store()
    if store is not None:
        store.delete_all()

    if path.exists():
        path.unlink()


def cache_metadata(df: pd.DataFrame) -> dict[str, str | int]:
    normalized = _normalize_cache_frame(df)
    if normalized.empty:
        return {
            "total": 0,
            "latest_fetched_at": "无",
            "latest_publish_time": "无",
        }

    fetched_times = pd.to_datetime(normalized["fetched_at"], errors="coerce", utc=True)
    publish_times = pd.to_datetime(normalized["publish_time"], errors="coerce")
    latest_fetched_at = fetched_times.max()
    latest_publish_time = publish_times.max()

    return {
        "total": len(normalized),
        "latest_fetched_at": (
            latest_fetched_at.isoformat().replace("+00:00", "Z")
            if pd.notna(latest_fetched_at)
            else "无"
        ),
        "latest_publish_time": (
            latest_publish_time.strftime("%Y-%m-%d %H:%M:%S")
            if pd.notna(latest_publish_time)
            else "无"
        ),
    }


def cache_to_display(df: pd.DataFrame) -> pd.DataFrame:
    normalized = _normalize_cache_frame(df)
    if normalized.empty:
        return empty_display_frame()

    display_df = pd.DataFrame(
        {
            "news_type": normalized["news_type"],
            "sector": normalized["sector"],
            "标题": normalized["title"],
            "来源媒体": normalized["source"],
            "发布时间": normalized["publish_time"],
            "原文链接": normalized["link"],
            "匹配关键词": normalized["keyword"],
            "新闻内容": normalized["content"],
            "event_category": normalized["event_category"],
            "related_sectors": normalized["related_sectors"],
            "reason": normalized["reason"],
        }
    )
    return display_df[DISPLAY_COLUMNS].reset_index(drop=True)


def display_to_cache(
    sector: str,
    news_df: pd.DataFrame,
    fetched_at: str | None = None,
    news_type: str = "sector_news",
    event_category: str = "",
    related_sectors: str = "",
    reason: str = "",
) -> pd.DataFrame:
    if news_df is None or news_df.empty:
        return empty_cache_frame()

    def get_column(column: str) -> pd.Series:
        if column not in news_df.columns:
            return pd.Series([""] * len(news_df), index=news_df.index, dtype="object")
        return news_df[column].fillna("").astype(str)

    def get_column_or_default(column: str, default: str) -> pd.Series:
        if column not in news_df.columns:
            return pd.Series([default] * len(news_df), index=news_df.index, dtype="object")
        return news_df[column].fillna(default).replace("", default).astype(str)

    cache_df = pd.DataFrame(
        {
            "news_type": get_column_or_default("news_type", news_type),
            "sector": get_column_or_default("sector", sector),
            "title": get_column("标题"),
            "source": get_column("来源媒体"),
            "publish_time": get_column("发布时间"),
            "link": get_column("原文链接"),
            "keyword": get_column("匹配关键词"),
            "content": get_column("新闻内容"),
            "event_category": get_column_or_default("event_category", event_category),
            "related_sectors": get_column_or_default("related_sectors", related_sectors),
            "reason": get_column_or_default("reason", reason),
            "fetched_at": (
                fetched_at if fetched_at is not None else
                get_column("fetched_at") if "fetched_at" in news_df else utc_now_iso()
            ),
        }
    )
    return _normalize_cache_frame(cache_df)


def combine_cache_frames(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    normalized_frames = [
        _normalize_cache_frame(frame)
        for frame in frames
        if frame is not None and not frame.empty
    ]
    if not normalized_frames:
        return empty_cache_frame()
    return _normalize_cache_frame(pd.concat(normalized_frames, ignore_index=True))


def refilter_external_event_cache(
    df: pd.DataFrame,
    external_events: dict[str, list[Any]],
    sectors_config: dict[str, Any] | None = None,
    llm_verifier: LLMVerifier | None = None,
    llm_cache: LLMValidationCache | None = None,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    warnings: list[str] = []
    try:
        normalized = _normalize_cache_frame(df)
    except Exception as exc:
        return empty_cache_frame(), (f"缓存重过滤失败，已丢弃缓存数据：{exc}",)

    if normalized.empty:
        return normalized, ()

    if df is not None and not df.empty and "news_type" not in df.columns:
        warnings.append("缓存缺少 news_type 字段，无法识别外部事件缓存，已按普通新闻保留。")

    kept_frames: list[pd.DataFrame] = []
    sector_df = normalized[normalized["news_type"].ne("external_event")]
    if not sector_df.empty:
        for sector, group_df in sector_df.groupby("sector", sort=False):
            sector_name = str(sector or "").strip()
            sector_config = (
                sectors_config.get(sector_name)
                if isinstance(sectors_config, dict)
                else None
            )
            sector_rules = high_risk_sector_rules(sector_name, sector_config)
            if not sector_rules:
                kept_frames.append(group_df)
                continue

            try:
                filtered_df = filter_external_event_news(
                    group_df,
                    sector_name,
                    sector_rules,
                    llm_verifier=llm_verifier,
                    llm_cache=llm_cache,
                )
            except Exception as exc:
                warnings.append(
                    f"高风险板块缓存「{sector_name}」重过滤失败，"
                    f"已丢弃 {len(group_df)} 条缓存新闻：{exc}"
                )
                continue

            kept_count = len(filtered_df) if not filtered_df.empty else 0
            dropped_count = len(group_df) - kept_count
            if dropped_count > 0:
                warnings.append(
                    f"高风险板块缓存「{sector_name}」已按新规则过滤 {dropped_count} 条旧缓存新闻。"
                )
            if kept_count > 0:
                kept_frames.append(_normalize_cache_frame(filtered_df))

    external_df = normalized[normalized["news_type"].eq("external_event")]
    if external_df.empty:
        return combine_cache_frames(kept_frames), tuple(warnings)

    if not isinstance(external_events, dict):
        warnings.append("外部事件规则配置无效，已丢弃缓存中的外部事件新闻。")
        return combine_cache_frames(kept_frames), tuple(warnings)

    for event_category, category_df in external_df.groupby("event_category", sort=False):
        category_name = str(event_category or "").strip()
        if not category_name or category_name not in external_events:
            warnings.append(
                f"外部事件缓存类别「{category_name or '未分类'}」缺少规则，"
                f"已丢弃 {len(category_df)} 条缓存新闻。"
            )
            continue

        try:
            filtered_df = filter_external_event_news(
                category_df,
                category_name,
                external_events[category_name],
                llm_verifier=llm_verifier,
                llm_cache=llm_cache,
            )
        except Exception as exc:
            warnings.append(
                f"外部事件缓存类别「{category_name}」重过滤失败，"
                f"已丢弃 {len(category_df)} 条缓存新闻：{exc}"
            )
            continue

        kept_count = len(filtered_df) if not filtered_df.empty else 0
        dropped_count = len(category_df) - kept_count
        if dropped_count > 0:
            warnings.append(
                f"外部事件缓存类别「{category_name}」已按新规则过滤 {dropped_count} 条旧缓存新闻。"
            )
        if kept_count > 0:
            kept_frames.append(_normalize_cache_frame(filtered_df))

    return combine_cache_frames(kept_frames), tuple(warnings)


def _deduplicate_cache_group(
    group: pd.DataFrame, sector: str, news_type: str,
) -> pd.DataFrame:
    display = cache_to_display(group).drop(columns=["sector"])
    display["fetched_at"] = group["fetched_at"].to_numpy()
    return display_to_cache(sector, deduplicate_news(display), news_type=news_type)


def deduplicate_cache(df: pd.DataFrame) -> pd.DataFrame:
    normalized = _normalize_cache_frame(df)
    if normalized.empty:
        return normalized

    deduped_frames: list[pd.DataFrame] = []
    sector_news_df = normalized[normalized["news_type"].ne("external_event")]
    for sector, sector_df in sector_news_df.groupby("sector", sort=False):
        deduped_frames.append(_deduplicate_cache_group(sector_df, sector, "sector_news"))

    external_df = normalized[normalized["news_type"].eq("external_event")]
    for _, category_df in external_df.groupby("event_category", sort=False):
        deduped_frames.append(_deduplicate_cache_group(category_df, "", "external_event"))

    return combine_cache_frames(deduped_frames)


def _incremental_key(record: dict[str, Any]) -> tuple[str, str, str, str] | None:
    """增量判重键：与 deduplicate_cache 的分组口径保持一致。

    同一篇稿子可能同时属于多个板块（AI 芯片既进人工智能也进半导体芯片），
    外部事件也会跨事件类别重复。只按链接判重会让先落库的那个分组独占这条
    新闻，其余分组从此再也拿不到它。
    """
    link = _normalize_link_for_dedupe(record.get("link"))
    if not link:
        return None
    if record["news_type"] == "external_event":
        return ("external_event", "", record["event_category"], link)
    return ("sector_news", record["sector"], "", link)


def _has_group_dimension(record: dict[str, Any]) -> bool:
    """这条新闻是否有可用的分组维度。

    板块新闻按 sector 分组，外部事件按 event_category 分组（sector 恒为空），
    两者的分组口径见 deduplicate_cache。都没有时只能退化为全库链接判重。
    """
    if str(record.get("news_type") or "") == "external_event":
        return True
    return bool(str(record.get("sector") or ""))


def filter_incremental_news(
    existing_cache: pd.DataFrame,
    fetched_cache: pd.DataFrame,
) -> pd.DataFrame:
    """挑出库里还没有的新闻。

    判重键见 _incremental_key：按 (类型, 板块, 事件类别, 链接) 比对，
    与 deduplicate_cache 的分组一致。抓取侧既没有板块也没有事件类别时
    （工具层未传板块的旧调用）退化为全库链接判重，宁可少留也不重复推送。
    没有链接的行保守保留。结果索引保留在标准化抓取表中的行号。
    """
    existing = _normalize_cache_frame(existing_cache)
    fetched = _normalize_cache_frame(fetched_cache)
    if fetched.empty or existing.empty:
        return fetched

    existing_keys = {
        key for record in existing.to_dict("records") if (key := _incremental_key(record))
    }
    existing_links = {key[3] for key in existing_keys}
    keep_mask = []
    for record in fetched.to_dict("records"):
        key = _incremental_key(record)
        if key is None:
            keep_mask.append(True)
        elif _has_group_dimension(record):
            keep_mask.append(key not in existing_keys)
        else:
            keep_mask.append(key[3] not in existing_links)
    if filter_log.isEnabledFor(logging.INFO):
        for item in fetched.loc[[not keep for keep in keep_mask]].to_dict("records"):
            filter_log.info("%s already_seen %s", news_fingerprint(item),
                            item["sector"] or item["event_category"])
    return fetched.loc[keep_mask]


def merge_cache(
    existing_cache: pd.DataFrame,
    new_cache: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    existing_deduped = deduplicate_cache(existing_cache)
    merged = deduplicate_cache(combine_cache_frames([existing_deduped, new_cache]))
    added_count = max(len(merged) - len(existing_deduped), 0)
    return merged, added_count
