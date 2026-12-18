"""单个检索器私有的有界结果缓存。L2 仅放行查询外壳变化，不猜测实体同义词。"""
from __future__ import annotations

import math
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


def _subject(query: str) -> str:
    # 保留公司、代码、正负号、日期、否定词、时态和词序；只接受白名单问法。
    return re.sub(r'^(?:请问|请查询|帮我查一下)\s*', '', query.rstrip('？?').strip())


def _unit(vector: list[float]) -> tuple[float, ...]:
    norm = math.hypot(*vector)
    return tuple(x / norm for x in vector) if norm else ()


@dataclass
class _Entry:
    expires: float
    rows: list[dict[str, Any]]
    vector: tuple[float, ...]


class QueryCache:
    def __init__(self, mode='exact', capacity=256, ttl=300.0, threshold=0.97):
        if mode not in ('off', 'exact', 'semantic'):
            raise ValueError('RAG_CACHE_MODE 必须为 off / exact / semantic')
        if capacity < 1 or not math.isfinite(ttl) or ttl <= 0 or not 0 < threshold <= 1:
            raise ValueError('缓存容量、TTL 必须为正，相似度阈值须在 (0, 1]')
        self.mode, self.capacity, self.ttl, self.threshold = mode, capacity, ttl, threshold
        self._entries: OrderedDict[tuple, _Entry] = OrderedDict()
        self._version = None

    @classmethod
    def from_env(cls):
        return cls(os.getenv('RAG_CACHE_MODE', 'exact').strip().lower(),
                   int(os.getenv('RAG_CACHE_CAPACITY', '256')),
                   float(os.getenv('RAG_CACHE_TTL', '300')),
                   float(os.getenv('RAG_CACHE_THRESHOLD', '0.97')))

    def invalidate_if_changed(self, version: tuple) -> None:
        if version != self._version:
            self._entries.clear()
            self._version = version

    def exact(self, key: tuple):
        entry = self._entries.get(key)
        if entry is None:
            return None
        if time.monotonic() >= entry.expires:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        # 检索结果仅含标量字段，不与调用方共享可变字典。
        return [row.copy() for row in entry.rows]

    def semantic(self, key: tuple, vector: list[float]):
        scope, query = key
        subject = _subject(query)
        if not subject:
            return None
        best, score = None, self.threshold
        unit = _unit(vector)
        now = time.monotonic()
        for candidate, entry in self._entries.items():
            if candidate[0] != scope or entry.expires <= now or not entry.rows:
                continue
            if _subject(candidate[1]) != subject or len(entry.vector) != len(unit):
                continue
            similarity = sum(a * b for a, b in zip(unit, entry.vector))
            if similarity >= score:
                best, score = candidate, similarity
        return self.exact(best) if best is not None else None

    def put(self, key: tuple, vector: list[float], rows: list[dict[str, Any]]) -> None:
        self._entries[key] = _Entry(time.monotonic() + self.ttl, [r.copy() for r in rows],
                                    _unit(vector) if self.mode == 'semantic' else ())
        self._entries.move_to_end(key)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
