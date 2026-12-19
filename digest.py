"""每日板块日报：用 LLM 把板块当天的新闻归纳成 3-5 句中文摘要。"""
from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd


MAX_DIGEST_ITEMS = 15
MAX_CONTENT_CHARS = 120

DIGEST_SYSTEM_PROMPT = (
    "你是A股行业新闻编辑。只根据给定的新闻归纳，"
    "不得编造事实、数字或引入给定新闻之外的信息。"
)

# 带引用版本：资料是编号的检索片段，结论后必须用 [n] 标注出处。
CITATION_SYSTEM_PROMPT = (
    "你是A股行业新闻编辑。只根据给定的资料归纳，"
    "不得编造事实、数字或引入资料之外的信息。"
    "标题只用于定位，事实和数字必须由所引 sources 的 snippet 正文直接支持。"
    "发布时间不等于事件日期，日期不明时不要写今日或昨日。"
    "保留预测、拟议和条件语气，不得写成既成事实。证据不足时省略该论断。"
    "每个结论后必须用 [编号] 标注来源，编号只能取自资料里的 n 字段。"
)


def build_digest_records(news_df: pd.DataFrame) -> list[dict[str, str]]:
    if news_df is None or news_df.empty:
        return []
    records: list[dict[str, str]] = []
    for row in news_df.head(MAX_DIGEST_ITEMS).to_dict("records"):
        records.append(
            {
                "title": str(row.get("标题", "")),
                "time": str(row.get("发布时间", "")),
                "source": str(row.get("来源媒体", "")),
                "summary": str(row.get("新闻内容", ""))[:MAX_CONTENT_CHARS],
            }
        )
    return records


def build_digest_prompt(sector: str, records: list[dict[str, str]]) -> str:
    payload = {
        "task": (
            f"用 3 到 5 句中文归纳「{sector}」板块今天的关键动态，"
            "指出整体偏利好、偏利空还是中性，并说明主要原因。"
            "直接输出连贯段落，不要列表符号，不要输出任务说明。"
        ),
        "news": records,
    }
    return json.dumps(payload, ensure_ascii=False)


def generate_sector_digest(
    verifier: Any,
    sector: str,
    records: list[dict[str, str]],
) -> str:
    if not records:
        return ""
    text = verifier.complete(DIGEST_SYSTEM_PROMPT, build_digest_prompt(sector, records))
    return " ".join(str(text or "").split())


def build_citation_prompt(
    sector: str,
    records: list[dict[str, str]],
    snippets: list[dict[str, Any]],
) -> str:
    """构造带编号资料的日报提示词；snippets 编号从 1 开始。"""
    sources = []
    for index, snippet in enumerate(snippets, start=1):
        sources.append({
            "n": index,
            "title": str(snippet.get("title", "")),
            "snippet": str(snippet.get("snippet", ""))[:200],
            "publish_time": str(snippet.get("publish_time", "")),
        })
    payload = {
        "task": (
            f"用 3 到 5 句中文归纳「{sector}」板块的关键动态，"
            "指出整体偏利好、偏利空还是中性，并说明主要原因。"
            "仅根据给定资料归纳，每个结论后用 [n] 标注引用编号（n 为 sources 里的 n），"
            "不要引用不存在的编号，不要编造资料之外的信息。"
            "直接输出连贯段落，不要列表符号，不要输出任务说明。"
        ),
        "sources": sources,
    }
    return json.dumps(payload, ensure_ascii=False)


def extract_citations(text: str, snippets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从日报文本中提取 [n] 引用编号，映射回片段；无效编号与重复编号丢弃。"""
    if not text:
        return []
    numbers: list[int] = []
    for raw in re.findall(r"\[(\d+)\]", text):
        number = int(raw)
        if 1 <= number <= len(snippets) and number not in numbers:
            numbers.append(number)
    citations = []
    for number in numbers:
        snippet = snippets[number - 1]
        citations.append({
            "index": number,
            "title": str(snippet.get("title", "")),
            "link": str(snippet.get("link", "")),
            "news_key": str(snippet.get("news_key", "")),
            "publish_time": str(snippet.get("publish_time", "")),
            "sector": str(snippet.get("sector", "")),
        })
    return citations


def generate_sector_digest_cited(
    verifier: Any,
    sector: str,
    records: list[dict[str, str]],
    snippets: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """带引用的日报：返回 (文本, citations)。无片段时退回普通日报且无引用。"""
    if not records:
        return "", []
    if not snippets:
        return generate_sector_digest(verifier, sector, records), []
    raw = verifier.complete(
        CITATION_SYSTEM_PROMPT, build_citation_prompt(sector, records, snippets)
    )
    text = " ".join(str(raw or "").split())
    return text, extract_citations(text, snippets)
