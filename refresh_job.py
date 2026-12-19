"""后台定时抓取脚本：供 GitHub Actions 或本地 cron 调用。

用法：
    python refresh_job.py                       # 增量抓取全部板块 + 外部事件
    python refresh_job.py --mode full           # 全量重建缓存
    python refresh_job.py --retention-days 60   # 调整缓存保留天数（0 表示不清理）

需要配置 SUPABASE_URL / SUPABASE_KEY 环境变量才能持久化到 Supabase，
未配置时写入本地 data/news_cache.csv（在 CI 上不会保留）。
"""
from __future__ import annotations

import argparse
import logging
import sys

from config_store import (
    unknown_event_sectors,
    ConfigUnavailableError,
    try_load_events_config,
    try_load_sectors_config,
)
from llm_provider import load_llm_verifier_from_env
from news_store import cache_backend_name, save_cache
from notify import push_daily_report, push_important_news
from refresh import index_saved_cache, prune_old_cache, run_full_refresh, run_incremental_refresh


def _print_warnings(label: str, warnings_by_key: dict[str, list[str]]) -> None:
    for key, warnings in warnings_by_key.items():
        for warning in warnings:
            print(f"[warning] {label}「{key}」：{warning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="后台抓取新闻并写入缓存")
    parser.add_argument(
        "--mode",
        choices=("incremental", "full"),
        default="incremental",
        help="incremental：合并新增新闻（默认）；full：全量重建缓存",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=30,
        help="缓存保留天数，超过的旧新闻会被清理；0 表示不清理（默认 30）",
    )
    parser.add_argument(
        "--no-notify",
        action="store_true",
        help="跳过重要新闻推送（默认在配置了推送通道时自动推送）",
    )
    parser.add_argument("--require-supabase", action="store_true",
                        help="没有 Supabase 持久化时终止任务")
    parser.add_argument(
        "--daily-report",
        action="store_true",
        help="刷新完成后推送每日早报（最近 24 小时要闻 Top 榜）",
    )
    parser.add_argument("--trace-filters", action="store_true", help="输出本地过滤原因和新闻指纹")
    args = parser.parse_args(argv)
    if args.trace_filters:
        logger = logging.getLogger("stock_news.filters")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            logger.addHandler(logging.StreamHandler())
    backend = cache_backend_name()
    if args.require_supabase and backend != "Supabase":
        print("[error] 缺少 Supabase 持久化配置，未运行刷新。")
        return 1

    try:
        sectors_config, sectors_config_error = try_load_sectors_config(strict=True)
        events_config, events_config_error = try_load_events_config(strict=True)
    except ConfigUnavailableError as exc:
        # 用默认配置继续跑会把自定义事件类别的缓存当成「缺少规则」删掉
        print(f"[error] {exc}，为避免按默认配置误删缓存本次不刷新。")
        return 1
    for error in (sectors_config_error, events_config_error):
        if error:
            print(f"[warning] {error}")

    llm_verifier, llm_notice = load_llm_verifier_from_env()
    if llm_notice:
        print(f"[info] {llm_notice}")

    for event, names in unknown_event_sectors(sectors_config, events_config["event_to_sectors"]).items():
        print(f"[warning] 事件「{event}」指向未配置板块：{names}")
    selected_sectors = list(sectors_config)
    print(
        f"[info] 缓存后端：{backend}，模式：{args.mode}，"
        f"板块 {len(selected_sectors)} 个，事件类别 {len(events_config['external_events'])} 个"
    )
    if backend != "Supabase":
        print("[warning] 未配置 Supabase，本次结果写入本地文件，在 CI 环境中不会保留。")

    refresh = run_full_refresh if args.mode == "full" else run_incremental_refresh
    outcome = refresh(
        selected_sectors,
        sectors_config,
        events_config["external_events"],
        events_config["event_to_sectors"],
        llm_verifier=llm_verifier,
    )

    _print_warnings("板块", outcome.sector_warnings)
    _print_warnings("事件", outcome.event_warnings)

    if outcome.read_error:
        print(f"[error] 读取现有缓存失败，为避免误删数据本次不写入：{outcome.read_error}")
        return 1

    if outcome.fetch_failed:
        print("[error] 抓取失败或全量结果为空，保留现有缓存，本次不写入。")
        return 1

    print(f"[info] 刷新计数：{outcome.counts}")
    final_cache = prune_old_cache(outcome.cache, args.retention_days)
    pruned_count = len(outcome.cache) - len(final_cache)
    save_cache(final_cache, base_cache=outcome.base_cache)
    if warning := index_saved_cache(final_cache):
        print(f"[warning] {warning}")
    print(
        f"[info] 完成：新增 {outcome.added_count} 条，"
        f"清理过期 {pruned_count} 条，缓存共 {len(final_cache)} 条。"
    )

    failed = False
    if not args.no_notify:
        try:
            failed = push_important_news(final_cache) is False
        except Exception as exc:
            failed = True
            print(f"[warning] 重要新闻推送异常：{type(exc).__name__}")
    if args.daily_report:
        try:
            if push_daily_report(final_cache, llm_verifier=llm_verifier) is False:
                failed = True
        except Exception as exc:
            failed = True
            print(f"[warning] 每日早报推送异常：{type(exc).__name__}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
