"""把缓存 DataFrame 接入 RAG 索引，供 refresh.py 合并缓存后调用。"""
from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from rag.store import IndexStats


def items_from_cache(cache_df: pd.DataFrame) -> list[dict[str, Any]]:
    """缓存列（title/content/sector/publish_time/source/link）转成切分输入。"""
    if cache_df is None or cache_df.empty:
        return []
    columns = {
        "title": "title",
        "content": "content",
        "sector": "sector",
        "publish_time": "publish_time",
        "source": "source",
        "link": "link",
    }
    items: list[dict[str, Any]] = []
    for row in cache_df.to_dict(orient="records"):
        item = {}
        for target, source in columns.items():
            value = row.get(source)
            if value is None or (isinstance(value, float) and pd.isna(value)):
                value = ""
            item[target] = str(value)
        items.append(item)
    return items


def index_cache_frame(
    cache_df: pd.DataFrame,
    store: Any,
    embedder: Any,
) -> IndexStats:
    """增量索引缓存里的新闻；重复链接不重算。"""
    return store.index_items(items_from_cache(cache_df), embedder)


def index_jsonl(path: Any, store: Any, embedder: Any) -> IndexStats:
    """从 JSONL 快照（如 data/gold_candidates.jsonl）建索引。"""
    import json
    from pathlib import Path

    items: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                items.append(json.loads(line))
    return store.index_items(items, embedder)


def main(argv: list[str] | None = None) -> int:
    """命令行建索引：python -m rag.index --jsonl data/gold_candidates.jsonl"""
    import argparse
    import json

    from rag.embed import get_embedder
    from rag.store import RAG_INDEX_PATH, RagStore

    parser = argparse.ArgumentParser(description="构建/增量更新 RAG 索引")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--jsonl", help="候选快照 JSONL（如 data/gold_candidates.jsonl）")
    source.add_argument("--cache", help="缓存 CSV（如 data/news_cache.csv）")
    parser.add_argument("--db", default=str(RAG_INDEX_PATH), help="SQLite 索引路径")
    args = parser.parse_args(argv)

    embedder = get_embedder()
    with RagStore(args.db) as store:
        if args.jsonl:
            stats = index_jsonl(args.jsonl, store, embedder)
        else:
            stats = index_cache_frame(pd.read_csv(args.cache), store, embedder)
        news_total = store.count_news()
        chunk_total = store.count_chunks()
    print(json.dumps({
        "added": stats.added,
        "updated": stats.updated,
        "skipped": stats.skipped,
        "chunks": stats.chunks,
        "news_total": news_total,
        "chunk_total": chunk_total,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
