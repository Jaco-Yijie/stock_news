"""编排板块新闻的 Planner、ReAct 决策、Critic 与日报工具。"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from agent import prompts
from fetcher import deduplicate_news
from rag.retrieve import collect_searches
from config_store import active_sectors, sector_snapshot
from fetcher import news_fingerprint
from tools import call_tool, tool_specs

logger = logging.getLogger(__name__)


class ChatLLM(Protocol):
    """决策层对 LLM 的最小依赖：纯文本进、纯文本出。"""

    def complete(
        self, system_prompt: str, user_prompt: str, temperature: float | None = None
    ) -> str: ...


# 决策循环里允许 Agent 调用的只读工具白名单（写操作不在其中）
EXECUTOR_ALLOWED_TOOLS = ("classify_news", "search_history", "search_news")
# no-rag 消融档：拿掉 search_news，其余不变
EXECUTOR_ALLOWED_TOOLS_NO_RAG = ("classify_news", "search_history")

# 允许的剔除类别，闭集。
#
# 这一层存在的理由：gold 集上创新药板块精确率 1.000、召回率 0.414，执行器把
# "不是核心进展""只是产业园配套"当成剔除理由——它做的是重要性判定，而系统的
# 定位是相关性过滤器。理由收成闭集后，"不够重要"在协议里无法表达，越权剔除
# 会被 guard_over_filtering 自动救回，而不是靠 prompt 恳求模型手下留情。
DROP_REASONS = {
    "off_topic": "与板块完全无关",
    "pure_quote": "纯指数或个股行情播报，没有具体主体或事件",
    "advertisement": "广告、开户、活动报名、产品促销",
    "tangential": "仅“经营范围含某业务”式挂靠，没有实质业务动作",
}

DEFAULT_MAX_TOOL_CALLS_PER_SECTOR = 12
MAX_RETRIEVAL_SNIPPETS = 10
AUTO_RETRIEVE_PER_ITEM = 2

# Planner / ReAct / Critic 必须确定性采样：同一批候选重复运行要得到同一份
# 决策，否则对比实验与 bad case 回放无法复现。
DECISION_TEMPERATURE = 0.0

# 逐层消融档位，用于测量各阶段的实际贡献而非只看端到端结果。
PIPELINE_FULL = "full"
PIPELINE_NO_PLANNER = "no-planner"
PIPELINE_NO_CRITIC = "no-critic"
PIPELINE_REACT_ONLY = "react-only"
PIPELINE_NO_RAG = "no-rag"
PIPELINE_RULES = "rules"
PIPELINES = (
    PIPELINE_FULL, PIPELINE_NO_PLANNER, PIPELINE_NO_CRITIC,
    PIPELINE_REACT_ONLY, PIPELINE_NO_RAG, PIPELINE_RULES,
)
_PLANNER_PIPELINES = (PIPELINE_FULL, PIPELINE_NO_CRITIC, PIPELINE_NO_RAG)
_CRITIC_PIPELINES = (PIPELINE_FULL, PIPELINE_NO_PLANNER, PIPELINE_NO_RAG)


def _usage_entry(record: Any) -> dict[str, Any]:
    return {
        "operation": record.operation, "model": record.model,
        "prompt_tokens": int(record.prompt_tokens),
        "completion_tokens": int(record.completion_tokens),
        "latency_ms": int(record.latency_ms),
        "retried": bool(record.retried), "ok": bool(record.ok),
    }


@dataclass
class DecisionLLM:
    """决策层对 ChatLLM 的包装：固定 temperature，并记录本轮调用账本。

    recorder 可选：传入时从 LLMCallRecorder 增量读取 usage / 重试信息；
    不传则 token 字段保持 0，行为与改动前一致。ChatLLM 协议签名不变。
    """

    llm: ChatLLM
    calls: int = 0
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0
    calls_log: list[dict[str, Any]] = field(default_factory=list)
    recorder: Any = None

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        before = len(self.recorder.records) if self.recorder is not None else 0
        started = time.monotonic()
        try:
            return self.llm.complete(
                system_prompt, user_prompt, temperature=DECISION_TEMPERATURE
            )
        finally:
            self.latency_ms += int((time.monotonic() - started) * 1000)
            if self.recorder is not None:
                for record in self.recorder.records[before:]:
                    self.prompt_tokens += int(record.prompt_tokens)
                    self.completion_tokens += int(record.completion_tokens)
                    if record.retried:
                        self.retries += 1
                    self.calls_log.append(_usage_entry(record))


@dataclass
class ToolCallRecord:
    tool: str
    args: dict[str, Any]
    ok: bool
    latency_ms: int


@dataclass
class SectorDecision:
    """一次板块决策的结果。

    rescued / drop_manifest / guard_mode 是校准护栏的取证字段：哪几条被救回、
    每条剔除用的什么理由、模型有没有按新协议给出清单。缺了它们就没法回答
    "这次召回是本来就该高，还是护栏拉的"。
    """

    kept_ids: list[str] = field(default_factory=list)
    reason: str = ""
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    rescued: list[str] = field(default_factory=list)
    drop_manifest: dict[str, str] = field(default_factory=dict)
    guard_mode: str = "manifest"   # manifest = 按剔除清单校验；legacy = 旧协议，照 kept_ids 执行
    # 决策过程中 search_news 返回的检索片段（编号 n 从 1 起），用于日报引用与 trace 回放
    retrieved: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SectorResult:
    sector: str
    fetched: int = 0
    after_dedupe: int = 0
    kept: list[dict[str, Any]] = field(default_factory=list)
    dropped_ids: list[str] = field(default_factory=list)
    agent_reason: str = ""
    agent_fallback: bool = False  # Agent 决策失败时是否走了规则兜底
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    llm_calls: int = 0
    error: str | None = None
    rescued_ids: list[str] = field(default_factory=list)
    drop_manifest: dict[str, str] = field(default_factory=dict)
    guard_mode: str = "manifest"
    # Phase 0 成本/延迟埋点：决策链路的 token、LLM 耗时、重试与端到端耗时
    llm_latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_retries: int = 0
    llm_model: str | None = None
    llm_call_log: list[dict[str, Any]] = field(default_factory=list)
    e2e_latency_ms: int = 0
    # Phase 3：检索片段与日报引用
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AgentReport:
    date: str
    sectors: list[SectorResult] = field(default_factory=list)
    digests: dict[str, str] = field(default_factory=dict)
    citations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    pushed: bool = False
    trace: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "sectors": len(self.sectors),
            "fetched": sum(s.fetched for s in self.sectors),
            "kept": sum(len(s.kept) for s in self.sectors),
            "fallback_sectors": sum(1 for s in self.sectors if s.agent_fallback),
            "tool_calls": sum(len(s.tool_calls) for s in self.sectors),
            "llm_calls": sum(s.llm_calls for s in self.sectors),
            "digests": len(self.digests),
            "pushed": self.pushed,
        }


def _parse_model_object(text: str) -> dict[str, Any] | None:
    """从模型输出中提取 JSON 对象，容忍代码围栏和首尾噪声。"""
    if not text:
        return None
    candidate = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    else:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            return None
        candidate = candidate[start : end + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _parse_agent_action(text: str) -> dict[str, Any] | None:
    data = _parse_model_object(text)
    return data if data is not None and "action" in data else None


def _plan_sector(
    sector: str, candidates: list[dict[str, Any]], llm: ChatLLM, *, compact: bool = False
) -> dict[str, str] | None:
    payload = {"sector": sector, "titles": [item["title"] for item in candidates]}
    try:
        plan = _parse_model_object(
            llm.complete(
                prompts.COMPACT_PLANNER_SYSTEM_PROMPT if compact else prompts.PLANNER_SYSTEM_PROMPT,
                json.dumps(payload, ensure_ascii=False, separators=(',', ':') if compact else None),
            )
        )
        if plan is None:
            raise ValueError("无效的计划")
        focus = plan.get("focus")
        strategy = plan.get("tool_strategy")
        if isinstance(focus, str):  # 兼容旧版 Planner
            focus = [focus]
        if (not isinstance(focus, list) or not 1 <= len(focus) <= 3
                or not all(isinstance(theme, str) and theme.strip() for theme in focus)
                or not isinstance(strategy, str) or not strategy.strip()):
            raise ValueError("无效的计划")
        return {"focus": "；".join(theme.strip()[:160] for theme in focus),
                "tool_strategy": strategy.strip()[:500]}
    except Exception as exc:
        logger.warning("板块「%s」Planner 已跳过（%s）", sector, type(exc).__name__)
        return None


def _review_selection(
    sector: str, kept: list[dict[str, Any]], examples: list[str], llm: ChatLLM, *, compact: bool = False
) -> tuple[list[str], str]:
    payload = {
        "sector": sector,
        "selected": [{"id": item["id"], "title": item["title"]} for item in kept],
        "past_false_positives": examples,
    }
    try:
        review = _parse_model_object(
            llm.complete(
                prompts.COMPACT_CRITIC_SYSTEM_PROMPT if compact else prompts.CRITIC_SYSTEM_PROMPT,
                json.dumps(payload, ensure_ascii=False, separators=(',', ':') if compact else None),
            )
        )
        if review is None or not isinstance(review.get("reason"), str):
            raise ValueError("无效的复核结果")
        remove_ids = review.get("remove_ids")
        if not isinstance(remove_ids, list) or not all(isinstance(item, str) for item in remove_ids):
            raise ValueError("无效的复核编号")
    except Exception as exc:
        logger.warning("板块「%s」Critic 已跳过（%s）", sector, type(exc).__name__)
        return [], ""
    removed = set(remove_ids)
    return [item["id"] for item in kept if item["id"] in removed], review["reason"][:500]


def _tool_docs(allowed_tools: tuple[str, ...] = EXECUTOR_ALLOWED_TOOLS) -> str:
    lines = []
    for spec in tool_specs():
        fn = spec["function"]
        if fn["name"] in allowed_tools:
            lines.append(f"- {fn['name']}: {fn['description']}")
    return "\n".join(lines)


def _drop_manifest(entries: Any) -> dict[str, str]:
    """把模型的 dropped 清单解析成 id -> why，非法条目直接丢弃。"""
    manifest: dict[str, str] = {}
    if not isinstance(entries, list):
        return manifest
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        item_id, why = entry.get("id"), entry.get("why")
        if isinstance(item_id, str) and isinstance(why, str):
            manifest[item_id.strip()] = why.strip()
    return manifest


def guard_over_filtering(
    candidates: list[dict[str, Any]],
    kept_ids: list[str],
    dropped: Any,
) -> tuple[list[str], list[str], dict[str, str], str]:
    """校验剔除清单：没有合法理由的剔除一律救回。

    返回 (最终保留, 被救回, 生效的剔除清单, 模式)。

    dropped 缺失或整体无法解析时返回 legacy 模式，照 kept_ids 原样执行：
    否则一次 schema 失误就会把整批候选全放回来，精确率当场崩掉。清单存在但
    漏写了某条、或写了闭集之外的理由（"不够重要"这类），才算越权剔除。
    """
    valid = {item["id"] for item in candidates}
    kept = [item_id for item_id in kept_ids if item_id in valid]
    if not isinstance(dropped, list):
        return kept, [], {}, "legacy"

    manifest = _drop_manifest(dropped)
    kept_set = set(kept)
    rescued = [
        item["id"]
        for item in candidates
        if item["id"] not in kept_set and manifest.get(item["id"]) not in DROP_REASONS
    ]
    kept_set.update(rescued)
    # 按候选顺序输出，不沿用模型给的顺序：同一输入两次运行的列表要一致。
    ordered = [item["id"] for item in candidates if item["id"] in kept_set]
    effective = {
        item_id: why
        for item_id, why in manifest.items()
        if item_id in valid and item_id not in kept_set
    }
    return ordered, rescued, effective, "manifest"


_SNIPPET_FIELDS = ("title", "snippet", "link", "news_key", "publish_time", "sector", "source")


def _normalize_snippet(hit: Any) -> dict[str, Any] | None:
    if not isinstance(hit, dict):
        return None
    title = str(hit.get("title") or "").strip()
    snippet = str(hit.get("snippet") or "").strip()
    if not title and not snippet:
        return None
    return {field: str(hit.get(field) or "") for field in _SNIPPET_FIELDS}


def _dedupe_snippets(hits: list[Any], seen: set[str]) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for hit in hits:
        snippet = _normalize_snippet(hit)
        if snippet is None:
            continue
        key = snippet.get("news_key") or snippet.get("link") or snippet["title"]
        if key in seen:
            continue
        seen.add(key)
        collected.append(snippet)
        if len(seen) >= MAX_RETRIEVAL_SNIPPETS:
            break
    return collected


def _number_snippets(snippets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**snippet, "n": index} for index, snippet in enumerate(snippets, start=1)]


def _auto_retrieve(sector: str, kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """决策阶段没调 search_news 时，用入选标题补检片段给日报做引用。

    检索是本地只读操作，不耗 LLM；任何失败都退化为空列表，不影响日报生成。
    """
    from tools import search_news as search_news_tool
    from tools.schemas import SearchNewsInput

    snippets: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in kept[:3]:
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        try:
            result = search_news_tool.search_news(
                SearchNewsInput(query=title, sector=sector, limit=AUTO_RETRIEVE_PER_ITEM)
            )
        except Exception as exc:  # noqa: BLE001 - 检索是旁路
            logger.warning("板块「%s」自动检索失败（%s）", sector, type(exc).__name__)
            continue
        if result.get("error"):
            logger.warning("板块「%s」自动检索不可用：%s", sector, result["error"])
            continue
        snippets.extend(_dedupe_snippets(result.get("items", []), seen))
        if len(snippets) >= MAX_RETRIEVAL_SNIPPETS:
            break
    return _number_snippets(snippets[:MAX_RETRIEVAL_SNIPPETS])


def _digest_block(sector: str, text: str, citations: list[dict[str, Any]]) -> str:
    block = f"<b>{escape(sector)}</b>\n{escape(text)}"
    if citations:
        lines = []
        for citation in citations:
            title = escape(str(citation.get("title", "")))
            link = str(citation.get("link", ""))
            ref = f"[{citation['index']}] {title}"
            lines.append(f"{ref} {escape(link)}" if link else ref)
        block += "\n来源：\n" + "\n".join(lines)
    return block


def _search_observation(items: list[dict[str, Any]]) -> str:
    """仅压缩 Executor 上下文，不截断 JSON，不影响日报的原始片段。"""
    lines = []
    for item in items:
        fields = {key: str(item.get(key) or '')[:size] for key, size in
                  [('title', 96), ('snippet', 128), ('publish_time', 20), ('source', 32)]}
        line = json.dumps(fields, ensure_ascii=False, separators=(',', ':'))
        if sum(map(len, lines)) + len(lines) + len(line) > 600:
            break
        lines.append(line)
    return '\n'.join(lines) or '[]'


def decide_sector_news(
    sector: str,
    candidates: list[dict[str, Any]],
    llm: ChatLLM,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS_PER_SECTOR,
    *,
    plan: dict[str, str] | None = None,
    allowed_tools: tuple[str, ...] = EXECUTOR_ALLOWED_TOOLS,
    compact: bool = False,
) -> SectorDecision:
    """Agent 决策循环：返回本板块的决策结果。

    协议：模型每轮输出一个 JSON 动作（tool 或 final）。
    兜底：超出预算或输出无法解析时抛 AgentDecisionError，由调用方走规则兜底。
    """
    if not candidates:
        return SectorDecision(reason="无候选新闻")

    tool_calls: list[ToolCallRecord] = []
    observations: list[str] = []
    retrieved: list[dict[str, Any]] = []
    seen_retrieved: set[str] = set()
    options = {"compact": True} if compact else {}
    system = prompts.executor_system_prompt(
        tool_docs=_tool_docs(allowed_tools), budget=max_tool_calls, **options
    )

    base_user = prompts.executor_user_prompt(sector, candidates)
    if plan is not None:
        base_user += "\n\nPlanner 的参考建议（仍须遵守分类规则和工具预算）：\n"
        base_user += json.dumps(plan, ensure_ascii=False)
    after_search = False
    for _round in range(max_tool_calls + 4):  # 预留几轮给 final 输出
        user = base_user
        if observations:
            user += "\n\n已获得的工具结果：\n" + "\n".join(observations)

        try:
            log = llm.calls_log if isinstance(llm, DecisionLLM) else []
            before = len(log)
            action = _parse_agent_action(llm.complete(system, user))
            if after_search and before and len(log) == before + 1:
                prev, curr = log[-2:]
                if prev['ok'] and curr['ok'] and prev['prompt_tokens'] and curr['prompt_tokens']:
                    curr['search_prompt_delta'] = curr['prompt_tokens'] - prev['prompt_tokens']
            after_search = False
        except Exception as exc:
            raise AgentDecisionError(f"模型调用失败（{type(exc).__name__}）") from exc
        if action is None:
            continue  # 输出无法解析，原样重试（temperature=0 时最多空转，受轮数上限保护）

        if action["action"] == "final":
            kept = action.get("kept_ids")
            if not isinstance(kept, list) or not all(isinstance(i, str) for i in kept):
                continue
            kept_ids, rescued, manifest, mode = guard_over_filtering(
                candidates, kept, action.get("dropped")
            )
            reason = str(action.get("reason", ""))
            if rescued:
                note = (
                    f"校准护栏救回 {len(rescued)} 条（{', '.join(rescued)}）："
                    f"剔除理由缺失或不在闭集内"
                )
                reason = f"{reason}；{note}" if reason else note
            return SectorDecision(
                kept_ids=kept_ids, reason=reason, tool_calls=tool_calls,
                rescued=rescued, drop_manifest=manifest, guard_mode=mode,
                retrieved=_number_snippets(retrieved),
            )

        if action["action"] == "tool":
            if len(tool_calls) >= max_tool_calls:
                observations.append("（工具预算已用尽，请立即输出 final 动作）")
                continue
            name = str(action.get("tool", ""))
            args = action.get("args") or {}
            if name not in allowed_tools or not isinstance(args, dict):
                observations.append(f"（工具 {name!r} 不在白名单或参数非法，请重新选择）")
                continue
            started = time.monotonic()
            result = call_tool(name, args)
            latency_ms = int((time.monotonic() - started) * 1000)
            tool_calls.append(
                ToolCallRecord(tool=name, args=args, ok=not result.get("error"), latency_ms=latency_ms)
            )
            if name == "search_news" and not result.get("error"):
                retrieved.extend(_dedupe_snippets(result.get("items", []), seen_retrieved))
            after_search = name == 'search_news' and not result.get('error')
            if after_search and (compact or os.getenv('RAG_COMPACT_CONTEXT') == '1'):
                observation = _search_observation(result.get('items', []))
            else:
                observation = json.dumps(result, ensure_ascii=False)[:800]
            observations.append(f"[{name}] {observation}")

    raise AgentDecisionError(f"板块「{sector}」Agent 未能在预算内给出 final 动作")


class AgentDecisionError(RuntimeError):
    pass


@sector_snapshot()
def run_agent(
    sectors: list[str],
    date: str,
    llm: ChatLLM | None,
    push: bool = False,
    max_tool_calls_per_sector: int = DEFAULT_MAX_TOOL_CALLS_PER_SECTOR,
    *,
    bad_cases_path: str | Path | None = None,
    feedback_cases_path: str | Path | None = None,
    compare: bool = False,
    pipeline: str = PIPELINE_FULL,
    candidates_by_sector: dict[str, list[dict[str, Any]]] | None = None,
    decisions_only: bool = False,
    compact: bool = False,
) -> AgentReport:
    """先复核分类决策，再排序生成日报；仅对比运行记录用于评测的候选快照。

    pipeline 用于逐层消融：full 走完整链路，no-planner / no-critic /
    react-only 依次关掉对应阶段，rules 完全不调 LLM 只做纯基线。

    candidates_by_sector 用于在固定候选快照上重放：命中板块跳过抓取与
    增量过滤，直接使用给定候选。评测必须在同一批候选上比较，重新抓取
    会得到另一批新闻，指标无法与已标注的 gold 集对齐。
    """
    if decisions_only and push:
        raise ValueError("仅评测决策时不能推送")
    if pipeline not in PIPELINES:
        raise ValueError(f"未知的 pipeline「{pipeline}」，可选：{'、'.join(PIPELINES)}")
    use_llm = llm is not None and pipeline != PIPELINE_RULES
    allowed_tools = (
        EXECUTOR_ALLOWED_TOOLS_NO_RAG if pipeline == PIPELINE_NO_RAG else EXECUTOR_ALLOWED_TOOLS
    )

    if candidates_by_sector is not None:
        active_sectors(local_only=True)
    report = AgentReport(date=date)
    examples: dict[str, list[str]] = {}
    if use_llm:
        from agent.bad_case import false_positive_examples

        try:
            examples = false_positive_examples(bad_cases_path, before=date, feedback_path=feedback_cases_path)
        except (OSError, ValueError) as exc:
            logger.warning("无法读取 bad case，Critic 将不使用历史样例（%s）", type(exc).__name__)

    prompt_options = {"compact": True} if compact else {}
    for sector in sectors:
        sector_started = time.monotonic()
        result = SectorResult(sector=sector)
        rag_events: list[dict[str, Any]] = []
        digest_usage: list[dict[str, Any]] = []
        digest_latency_ms = None

        replayed = (candidates_by_sector or {}).get(sector)
        if replayed is not None:
            items = list(replayed)
            result.fetched = len(items)
            candidates = items
            fresh: dict[str, Any] = {}   # 重放不做增量过滤，后续快照判断按“无错误”处理
        else:
            fetched = call_tool("fetch_sector_news", {"sector": sector})
            if fetched.get("error"):
                result.error = f"fetch: {fetched['error']}"
                report.sectors.append(result)
                report.trace.append({"sector": sector, "snapshot_error": "抓取失败",
                                     "pipeline": pipeline, "delivery": "skipped"})
                continue
            items = fetched.get("items", [])
            result.fetched = len(items)

            fresh = call_tool("filter_new_news", {"items": items, "sector": sector})
            if fresh.get("error"):
                result.error = f"filter_new_news: {fresh['error']}"
                logger.warning("板块「%s」增量过滤失败，继续使用返回的候选新闻", sector)
            candidates = fresh.get("items", items if fresh.get("error") else [])
        remaining = {news_fingerprint(item) for item in candidates}
        seen = [key for item in items if (key := news_fingerprint(item)) not in remaining]
        result.after_dedupe = len(candidates)
        candidates = [
            {**item, "id": f"n{idx}", "title": item.get("标题") or "",
             "summary": item.get("新闻内容") or ""}
            for idx, item in enumerate(candidates)
        ]

        plan = None
        critic_removed: list[str] = []
        critic_reason = ""
        if candidates and not use_llm:
            _rule_fallback(
                result, candidates,
                reason="消融：仅规则" if llm is not None else "未配置 LLM",
            )
        elif candidates and use_llm:
            decision_llm = DecisionLLM(llm, recorder=getattr(llm, "recorder", None))
            if pipeline in _PLANNER_PIPELINES:
                plan = _plan_sector(sector, candidates, decision_llm, **prompt_options)
            try:
                with collect_searches(rag_events, 'executor'):
                    decision = decide_sector_news(
                        sector, candidates, decision_llm, max_tool_calls=max_tool_calls_per_sector,
                        plan=plan, allowed_tools=allowed_tools, **prompt_options,
                    )
                result.tool_calls = decision.tool_calls
                result.retrieved = decision.retrieved
                result.agent_reason = decision.reason
                result.rescued_ids = decision.rescued
                result.drop_manifest = decision.drop_manifest
                result.guard_mode = decision.guard_mode
                kept_set = set(decision.kept_ids)
                result.kept = [c for c in candidates if c["id"] in kept_set]
                if result.kept and pipeline in _CRITIC_PIPELINES:
                    critic_removed, critic_reason = _review_selection(
                        sector, result.kept, examples.get(sector, []), decision_llm,
                        **prompt_options,
                    )
                    kept_set.difference_update(critic_removed)
                    result.kept = [c for c in result.kept if c["id"] in kept_set]
                result.dropped_ids = [c["id"] for c in candidates if c["id"] not in kept_set]
            except AgentDecisionError as exc:
                _rule_fallback(result, candidates, reason=str(exc))
            result.llm_calls = decision_llm.calls
            result.llm_latency_ms = decision_llm.latency_ms
            result.prompt_tokens = decision_llm.prompt_tokens
            result.completion_tokens = decision_llm.completion_tokens
            result.llm_retries = decision_llm.retries
            result.llm_model = getattr(llm, "model", None)
            result.llm_call_log = list(decision_llm.calls_log)

        selected_ids = {item["id"] for item in result.kept}
        snapshot = {}
        if compare and fresh.get("error"):
            snapshot = {"snapshot_error": "增量过滤失败"}
        elif compare:
            snapshot = {
                "candidate_items": [_trace_item(item) for item in candidates],
                "agent_selected": [_trace_item(item) for item in result.kept],
                "rules_selected": _rules_snapshot(sector, candidates),
            }

        ranking_failed = False
        decision_e2e_latency_ms = int((time.monotonic() - sector_started) * 1000)
        dedupe_removed: list[str] = []
        if result.kept and not decisions_only:
            frame = pd.DataFrame(result.kept)
            if "发布时间" not in frame:
                frame["发布时间"] = ""
            unique_ids = set(deduplicate_news(frame)["id"])
            dedupe_removed = [item["id"] for item in result.kept if item["id"] not in unique_ids]
            analyzed = []
            for item in result.kept:
                if item["id"] not in unique_ids:
                    continue
                sentiment = call_tool(
                    "analyze_sentiment",
                    {"title": item.get("title", ""), "content": item.get("summary", ""),
                     "sectors": [sector]},
                )
                item["analysis"] = sentiment.get("analysis", {})
                analyzed.append(item)
            ranked = call_tool("rank_news", {"items": analyzed})
            ranking_failed = bool(ranked.get("error"))
            if ranking_failed:
                result.error = "排序失败，按原顺序截取"
            result.kept = ranked.get("items", analyzed)[:10]

        if result.kept and not decisions_only and pipeline != PIPELINE_RULES:
            if pipeline == PIPELINE_NO_RAG:
                snippets = []
            else:
                with collect_searches(rag_events, 'digest'):
                    snippets = result.retrieved or _auto_retrieve(sector, result.kept)
            result.retrieved = snippets
            recorder = getattr(llm, "recorder", None)
            before = len(recorder.records) if recorder is not None else 0
            digest_started = time.monotonic()
            digest = call_tool(
                "compose_digest",
                {"sector": sector, "items": result.kept, "snippets": snippets},
            )
            digest_latency_ms = int((time.monotonic() - digest_started) * 1000)
            if recorder is not None:
                digest_usage = [_usage_entry(entry) for entry in recorder.records[before:]]
            citations = digest.get("citations")
            if isinstance(citations, list):
                result.citations = [c for c in citations if isinstance(c, dict)]
            text = digest.get("digest")
            if not digest.get("error") and isinstance(text, str) and text.strip():
                report.digests[sector] = text
                if result.citations:
                    report.citations[sector] = result.citations
            else:
                result.error = "日报生成失败或内容为空"

        final_ids = {item["id"] for item in result.kept}
        rejected = "rule_miss" if result.agent_fallback else "agent_rejected"
        dispositions = []
        for item in candidates:
            key = item["id"]
            if key in final_ids:
                stage = "pending_review" if item.get("pending_review") else "selected"
            elif key in dedupe_removed:
                stage = "duplicate"
            elif key in selected_ids:
                stage = "outside_top10"
            elif key in critic_removed:
                stage = "critic_rejected"
            else:
                stage = rejected
            dispositions.append({"id": key, "stage": stage, "fingerprint": news_fingerprint(item)})

        result.e2e_latency_ms = int((time.monotonic() - sector_started) * 1000)
        report.sectors.append(result)
        report.trace.append(
            {
                "sector": sector,
                "pipeline": pipeline,
                "replay": replayed is not None,
                "fetched": result.fetched,
                "after_dedupe": result.after_dedupe,
                "seen_fingerprints": seen,
                "incremental_removed": result.fetched - result.after_dedupe,
                "incremental_failed": bool(fresh.get("error")),
                "classified": len(selected_ids),
                "truncated": len((selected_ids - final_ids).difference(dedupe_removed)),
                "dispositions": dispositions,
                "ranking_failed": ranking_failed,
                "digest_ready": sector in report.digests,
                "delivery": "skipped" if push else "not_requested",
                "kept": len(result.kept),
                "kept_items": [_trace_item(item) for item in result.kept],
                "agent_fallback": result.agent_fallback,
                "agent_reason": result.agent_reason,
                "rescued": result.rescued_ids,
                "drop_manifest": result.drop_manifest,
                "guard_mode": result.guard_mode,
                "plan": plan,
                "critic_removed": critic_removed,
                "dedupe_removed": dedupe_removed,
                "critic_reason": critic_reason,
                "llm_calls": result.llm_calls,
                "llm_latency_ms": result.llm_latency_ms,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "llm_retries": result.llm_retries,
                "llm_model": result.llm_model,
                "llm_call_log": result.llm_call_log,
                "digest_llm_call_log": digest_usage,
                "digest_latency_ms": digest_latency_ms,
                "prompt_profile": "compact" if compact else "standard",
                "decisions_only": decisions_only,
                "decision_e2e_latency_ms": decision_e2e_latency_ms,
                "e2e_latency_ms": result.e2e_latency_ms,
                "retrieval": result.retrieved,
                "rag_events": rag_events,
                "citations": result.citations,
                "digest": report.digests.get(sector, ""),
                "tool_calls": [
                    {"tool": r.tool, "ok": r.ok, "latency_ms": r.latency_ms}
                    for r in result.tool_calls
                ],
                **snapshot,
            }
        )

    if push and report.digests:
        content = "\n\n".join(
            _digest_block(sector, text, report.citations.get(sector, []))
            for sector, text in report.digests.items()
        )
        pushed = call_tool(
            "push_telegram",
            {
                "title": f"板块日报 {date}", "content": content,
                "feedback_items": [
                    {"date": date, "sector": result.sector, "title": item["title"],
                     "link": item.get("原文链接", "")}
                    for result in report.sectors if report.digests.get(result.sector)
                    for item in result.kept
                ],
            },
        )
        report.pushed = bool(pushed.get("sent", pushed.get("ok"))) and not pushed.get("error")
        for record in report.trace:
            if record.get("digest_ready"):
                record["delivery"] = "sent" if report.pushed else "failed"

    return report


def _trace_item(item: dict[str, Any]) -> dict[str, str]:
    return {
        "id": item.get("id", ""),
        "title": item.get("title", ""),
        "link": item.get("原文链接", ""),
    }


def _rules_snapshot(
    sector: str, candidates: list[dict[str, Any]]
) -> list[dict[str, str]] | None:
    selected = []
    for item in candidates:
        classified = call_tool("classify_news", {
            "sector": sector, "title": item["title"], "content": item["summary"],
            "use_llm": False,
        })
        if classified.get("error"):
            logger.warning("板块「%s」规则侧分类失败，本次跳过比较", sector)
            return None
        if classified.get("matched"):
            selected.append(_trace_item(item))
    return selected


def _rule_fallback(result: SectorResult, candidates: list[dict[str, Any]], reason: str) -> None:
    """Agent 不可用时的规则兜底：与现有 classifier 行为一致。"""
    kept = []
    for item in candidates:
        classified = call_tool(
            "classify_news",
            {"title": item.get("title", ""), "content": item.get("summary", ""),
             "sector": result.sector, "use_llm": False},
        )
        if classified.get("error"):
            result.error = "规则兜底失败，保留候选待复核"
            item["pending_review"] = True
            kept.append(item)
        elif classified.get("matched"):
            kept.append(item)
    result.kept = kept
    result.agent_fallback = True
    result.agent_reason = f"规则兜底（{reason}）"
