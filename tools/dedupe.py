"""工具：增量过滤。与历史缓存比对，只保留尚未入库的新闻。"""
from __future__ import annotations

from typing import Any

import pandas as pd

import news_store

from .schemas import FilterNewNewsInput


def filter_new_news(input: FilterNewNewsInput) -> dict[str, Any]:
    """按链接判重，剔除缓存中已存在的新闻。

    items 为展示层格式（标题/新闻内容/发布时间/原文链接）。
    返回 {"total_in", "kept", "dropped", "items", "error"}，items 保持输入格式。
    缓存读取失败时保守处理：全部保留，并在 error 中说明原因。
    """
    if not input.items:
        return {"total_in": 0, "kept": 0, "dropped": 0, "items": [], "error": None}

    cache = news_store.read_cache()
    if cache.error:
        return {
            "total_in": len(input.items),
            "kept": len(input.items),
            "dropped": 0,
            "items": input.items,
            "error": f"缓存不可用，未做增量过滤：{cache.error}",
        }

    # 缓存内部是英文列（link/title/...），先转到缓存格式再判重，输出转回展示格式
    fetched_cache = news_store.display_to_cache(input.sector, pd.DataFrame(input.items))
    filtered = news_store.filter_incremental_news(cache.data, fetched_cache)
    if filtered.empty:
        return {"total_in": len(input.items), "kept": 0,
                "dropped": len(input.items), "items": [], "error": None}

    kept = [input.items[position] for position in filtered.index]

    return {
        "total_in": len(input.items),
        "kept": len(kept),
        "dropped": len(input.items) - len(kept),
        "items": kept,
        "error": None,
    }
