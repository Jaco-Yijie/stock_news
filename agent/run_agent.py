"""Agent 日报入口：python -m agent.run_agent --sectors 半导体芯片 人工智能 [--push] [--dry-run]

与现有 daily-report workflow 并存：W2 期间新旧并行，便于对比效果。
环境变量沿用 llm_provider 的约定（LLM_VERIFY_PROVIDER / 各供应商 KEY / ENDPOINT / MODEL），
推送沿用 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID。
"""
from __future__ import annotations

import argparse
import json
import sys

from agent.eval import load_candidates
from agent.graph import PIPELINES, PIPELINE_RULES, run_agent
from agent.bad_case import BAD_CASES_PATH
from feedback_store import FEEDBACK_CASES
from llm_provider import load_llm_verifier_from_env
from config_store import active_sectors, sector_snapshot
from time_utils import now_utc8_naive
from tools.digest import set_llm_verifier


@sector_snapshot()
def main() -> int:
    parser = argparse.ArgumentParser(description="Agent 驱动的板块新闻日报")
    parser.add_argument("--sectors", nargs="+", default=None,
                        help="板块名列表，默认取当前配置排序后前 3 个（试运行）")
    parser.add_argument("--all", action="store_true", help="跑全部板块（并行对比用）")
    parser.add_argument("--date", default=now_utc8_naive().date().isoformat())
    parser.add_argument("--push", action="store_true", help="推送到 Telegram")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印决策与日报，不推送（默认即如此，显式标记便于 CI 阅读）")
    parser.add_argument("--trace-out", default="agent_trace.jsonl",
                        help="决策 trace 输出文件（JSONL，每行一个板块）")
    parser.add_argument("--compare", action="store_true", help="记录同批候选的规则基线，供对比及评测")
    parser.add_argument("--bad-cases", default=BAD_CASES_PATH, help="Critic 读取的人工标注案例 JSONL")
    parser.add_argument("--feedback-cases", default=FEEDBACK_CASES, help="Telegram 反馈案例 JSONL")
    parser.add_argument("--replay", default=None, metavar="PATH",
                        help="在固定候选快照上重放，跳过抓取与增量过滤；"
                             "评测时用它保证与 gold 集同批")
    parser.add_argument("--pipeline", choices=PIPELINES, default="full",
                        help="消融档位：full 完整链路，no-planner / no-critic / "
                             "react-only 逐层关闭，rules 不调 LLM 只做基线")
    parser.add_argument("--decisions-only", action="store_true",
                        help="仅评测分类，不生成日报、不推送；需配合 --replay --compare")
    parser.add_argument("--compact", action="store_true",
                        help="实验档：精简三阶段决策提示和 Executor 检索上下文")
    args = parser.parse_args()
    if args.decisions_only and (not args.replay or not args.compare or args.push):
        parser.error("--decisions-only 需要 --replay --compare，且不能与 --push 同用")

    snapshot = load_candidates(args.replay) if args.replay else None

    available = active_sectors(local_only=snapshot is not None)
    if args.sectors:
        sectors = args.sectors
    elif snapshot is not None:
        sectors = sorted(snapshot)
    else:
        sectors = sorted(available) if args.all else sorted(available)[:3]

    invalid = [s for s in sectors if s not in available]
    if invalid:
        print(f"未知板块：{invalid}，请检查当前板块配置", file=sys.stderr)
        return 2

    if snapshot is not None:
        # 重放时绝不能混入实时抓取的板块：两批候选混在一个 run 里，
        # 评测就再也对不上 gold 集，而且不会有任何报错。
        missing = [s for s in sectors if s not in snapshot]
        if missing:
            print(f"[warn] 以下板块不在快照中，已跳过：{missing}", file=sys.stderr)
            sectors = [s for s in sectors if s in snapshot]
        if not sectors:
            print("快照里没有可用板块，终止。", file=sys.stderr)
            return 2
        print(f"[info] 重放 {len(sectors)} 个板块 / "
              f"{sum(len(v) for v in snapshot.values())} 条候选", file=sys.stderr)

    llm = None
    if args.pipeline != PIPELINE_RULES:
        llm, reason = load_llm_verifier_from_env()
        if llm is None:
            if args.decisions_only:
                print(f"[error] {reason}；评测不允许规则兜底。", file=sys.stderr)
                return 2
            print(f"[warn] {reason} 将走规则兜底。", file=sys.stderr)
    elif args.push and not args.dry_run:
        parser.error("纯规则评测不生成日报，不能与 --push 同用")
    set_llm_verifier(llm)

    report = run_agent(
        sectors, date=args.date, llm=llm, push=args.push and not args.dry_run,
        bad_cases_path=args.bad_cases, feedback_cases_path=args.feedback_cases,
        compare=args.compare, pipeline=args.pipeline,
        candidates_by_sector=snapshot, decisions_only=args.decisions_only, compact=args.compact,
    )

    with open(args.trace_out, "a", encoding="utf-8") as fh:
        for record in report.trace:
            fh.write(json.dumps({"date": args.date, **record}, ensure_ascii=False) + "\n")

    print(json.dumps(report.summary(), ensure_ascii=False, indent=2))
    for sector, text in report.digests.items():
        print(f"\n===== {sector} =====\n{text}")
    if getattr(llm, "account_overdue", False):
        print("[error] 豆包账户欠费，已停止后续模型请求。恢复后请重新运行。", file=sys.stderr)
        return 1
    if not report.sectors or all(s.error for s in report.sectors):
        return 1
    if args.push and not args.dry_run and report.digests and not report.pushed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
