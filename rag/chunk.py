"""新闻切分：标题 + 正文按句子边界切块，带重叠与元数据。

约定：
- 每块正文 300–500 字（默认），相邻块重叠 50–100 字；短于一块的新闻只有 1 块。
- 标题拼到每块开头（`标题\\n正文`），保证每块脱离上下文也可检索。
- 元数据：news_key（归一化链接 id）、sector、publish_time、source、title、link。
- 超长单句无法按句切时，按 `max_chars - overlap` 步长硬切，仍保留重叠。
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable

from fetcher import _normalize_link_for_dedupe

DEFAULT_MAX_CHARS = 500
DEFAULT_MIN_CHARS = 300
DEFAULT_OVERLAP = 80
MAX_OVERLAP = 100

_HTML_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"[ \t\r\f\v\u3000]+")
# 句子结束符；换行也视为边界。
_BOUNDARY = set("。！？；!?;…\n")


def normalize_news_key(link: Any, title: Any = "") -> str:
    """新闻主键：优先用归一化后的链接；无链接时退回标题哈希。"""
    normalized_link = _normalize_link_for_dedupe(link)
    if normalized_link:
        return normalized_link
    normalized_title = _clean(title)
    if not normalized_title:
        return ""
    digest = hashlib.sha1(normalized_title.casefold().encode("utf-8")).hexdigest()[:16]
    return f"title:{digest}"


def _clean(value: Any) -> str:
    text = "" if value is None else str(value)
    text = _HTML_TAG.sub("", text)
    text = text.replace("\u3000", " ")
    return text.strip()


def _clean_body(value: Any) -> str:
    text = _clean(value)
    lines = [_WHITESPACE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _pick(item: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = item.get(key)
        if value not in (None, ""):
            return _clean(value)
    return ""


def _boundaries(text: str) -> list[int]:
    """返回所有「句子结束后」的切分位置（即下一句的起点）。"""
    positions: list[int] = []
    for index, char in enumerate(text):
        if char in _BOUNDARY and index + 1 < len(text):
            positions.append(index + 1)
    return positions


def _split_body(body: str, max_chars: int, min_chars: int, overlap: int) -> list[str]:
    """贪心切分：尽量在 [pos+min_chars, pos+max_chars] 内最后一个句子边界处切。

    找不到边界（超长单句）时在 pos+max_chars 硬切。
    下一块起点回退 overlap 字，并尽量对齐到该窗口内的句子起点。
    """
    length = len(body)
    if length <= max_chars:
        return [body]

    boundaries = _boundaries(body)
    chunks: list[str] = []
    start = 0
    while start < length:
        hard_end = min(start + max_chars, length)
        if hard_end >= length:
            chunks.append(body[start:])
            break

        # 在 [start+min_chars, hard_end] 内找最后一个句子边界
        cut = hard_end
        for position in reversed(boundaries):
            if position <= start + min_chars - 1:
                break
            if position <= hard_end:
                cut = position
                break

        chunks.append(body[start:cut])

        next_start = cut - overlap
        # 回退后对齐到窗口内最早的句子起点，保证重叠不超过 overlap 且不截断句子
        if boundaries:
            aligned = next(
                (p for p in boundaries if next_start <= p <= cut), next_start
            )
            next_start = aligned
        start = max(start + 1, next_start)
    return chunks


def chunk_news(
    item: dict[str, Any],
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[dict[str, Any]]:
    """把一条新闻切成带元数据的块；空标题且空正文返回空列表。"""
    if max_chars <= 0 or min_chars <= 0 or min_chars > max_chars:
        raise ValueError("max_chars/min_chars 必须为正且 min_chars <= max_chars")
    if overlap < 0 or overlap > MAX_OVERLAP or overlap * 2 > max_chars:
        raise ValueError(f"overlap 必须在 0..{MAX_OVERLAP} 且不超过 max_chars 的一半")

    title = _pick(item, "title", "标题")
    body = _clean_body(_pick(item, "content", "新闻内容", "summary", "摘要"))
    if not title and not body:
        return []

    link = _pick(item, "link", "原文链接")
    key = normalize_news_key(link, title)
    sector = _pick(item, "sector", "板块")
    publish_time = _pick(item, "publish_time", "发布时间")
    source = _pick(item, "source", "来源", "来源媒体")

    bodies = _split_body(body, max_chars, min_chars, overlap) if body else [""]

    chunks: list[dict[str, Any]] = []
    for index, piece in enumerate(bodies):
        if title and piece:
            text = f"{title}\n{piece}"
        else:
            text = title or piece
        chunks.append({
            "news_key": key,
            "chunk_index": index,
            "text": text,
            "title": title,
            "sector": sector,
            "publish_time": publish_time,
            "source": source,
            "link": link,
        })
    return chunks


def iter_chunks(items: Iterable[dict[str, Any]], **kwargs: Any) -> Iterable[dict[str, Any]]:
    for item in items:
        yield from chunk_news(item, **kwargs)
