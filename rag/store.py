"""RAG 索引存储：SQLite 单文件，零运维、离线可测。

- `news_docs` 按 news_key 记录内容哈希与嵌入模型：同 key 同内容同模型不重算。
- `chunks` 存切分块、元数据与向量 BLOB（float32 小端）。
- `chunks_fts` 是 trigram 分词的 FTS5 表，供 Phase 2 的关键词检索用。
- 数据量千条级，向量检索用 Python 余弦暴力扫描；后续可换 sqlite-vec。
"""
from __future__ import annotations

import hashlib
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from paths import DATA_DIR
from rag.chunk import chunk_news, normalize_news_key
from rag.embed import deserialize_embedding, serialize_embedding

RAG_INDEX_PATH = DATA_DIR / "rag_index.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS news_docs (
    news_key TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    sector TEXT NOT NULL DEFAULT '',
    publish_time TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    link TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    embed_model TEXT NOT NULL,
    indexed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    news_key TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    sector TEXT NOT NULL DEFAULT '',
    publish_time TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    link TEXT NOT NULL DEFAULT '',
    embedding BLOB NOT NULL,
    embed_model TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_news_key ON chunks(news_key);
CREATE INDEX IF NOT EXISTS idx_chunks_sector ON chunks(sector);
"""
# FTS5 虚拟表必须单独建表（USING fts5）。
_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, news_key UNINDEXED, chunk_index UNINDEXED, tokenize='trigram'
);
"""


@dataclass(frozen=True)
class IndexStats:
    added: int = 0
    updated: int = 0
    skipped: int = 0
    chunks: int = 0

    def __add__(self, other: "IndexStats") -> "IndexStats":
        return IndexStats(
            added=self.added + other.added,
            updated=self.updated + other.updated,
            skipped=self.skipped + other.skipped,
            chunks=self.chunks + other.chunks,
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pick(item: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = item.get(key)
        if value not in (None, ""):
            return str(value).strip()
    return ""


def _content_hash(title: str, content: str) -> str:
    payload = f"{title}\n{content}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class RagStore:
    def __init__(self, path: str | Path = RAG_INDEX_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        try:
            self._conn.executescript(_FTS_SCHEMA)
        except sqlite3.OperationalError as exc:
            raise RuntimeError(f"SQLite 不支持 FTS5 trigram：{exc}") from exc

    # ---------- 生命周期 ----------

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "RagStore":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # ---------- meta ----------

    def _get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def embedding_dimension(self) -> int | None:
        value = self._get_meta("embedding_dim")
        return None if value is None else int(value)

    # ---------- 写入 ----------

    def index_items(
        self,
        items: Iterable[dict[str, Any]],
        embedder: Any,
        *,
        max_chars: int | None = None,
        overlap: int | None = None,
    ) -> IndexStats:
        """增量入库：按 news_key 去重，内容与嵌入模型都没变则跳过不重算。"""
        model = str(getattr(embedder, "model_name", "unknown"))
        stats = IndexStats()

        for item in items:
            title = _pick(item, "title", "标题")
            content = _pick(item, "content", "新闻内容", "summary", "摘要")
            link = _pick(item, "link", "原文链接")
            key = normalize_news_key(link, title)
            if not key:
                continue
            digest = _content_hash(title, content)

            existing = self._conn.execute(
                "SELECT content_hash, embed_model FROM news_docs WHERE news_key = ?",
                (key,),
            ).fetchone()
            if (
                existing is not None
                and existing["content_hash"] == digest
                and existing["embed_model"] == model
            ):
                stats = stats + IndexStats(skipped=1)
                continue

            chunk_kwargs: dict[str, Any] = {}
            if max_chars is not None:
                chunk_kwargs["max_chars"] = max_chars
            if overlap is not None:
                chunk_kwargs["overlap"] = overlap
            chunks = chunk_news(item, **chunk_kwargs)

            # 先算完嵌入再落库：嵌入失败时事务回滚，不留半条新闻。
            texts = [c["text"] for c in chunks]
            vectors = embedder.embed_texts(texts) if texts else []
            if len(vectors) != len(chunks):
                raise ValueError(
                    f"嵌入数量不匹配：{len(vectors)} 个向量对应 {len(chunks)} 个块"
                )
            for vector in vectors:
                self._check_dimension(len(vector), persist_if_new=True)

            self._write_news(key, digest, model, chunks, vectors,
                             update=existing is not None)
            stats = stats + IndexStats(
                added=0 if existing is not None else 1,
                updated=1 if existing is not None else 0,
                chunks=len(chunks),
            )

        self._conn.commit()
        return stats

    def _check_dimension(self, dimension: int, *, persist_if_new: bool = False) -> None:
        current = self.embedding_dimension()
        if current is None:
            if persist_if_new:
                self._set_meta("embedding_dim", str(dimension))
            return
        if current != dimension:
            raise ValueError(f"向量维度不一致：索引为 {current}，本次为 {dimension}")

    def _write_news(
        self,
        key: str,
        digest: str,
        model: str,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
        *,
        update: bool,
    ) -> None:
        first = chunks[0] if chunks else {}
        if update:
            self._conn.execute("DELETE FROM chunks WHERE news_key = ?", (key,))
            self._conn.execute("DELETE FROM chunks_fts WHERE news_key = ?", (key,))
        self._conn.execute(
            "INSERT INTO news_docs(news_key, title, sector, publish_time, source, link,"
            " content_hash, embed_model, indexed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(news_key) DO UPDATE SET title=excluded.title,"
            " sector=excluded.sector, publish_time=excluded.publish_time,"
            " source=excluded.source, link=excluded.link,"
            " content_hash=excluded.content_hash, embed_model=excluded.embed_model,"
            " indexed_at=excluded.indexed_at",
            (
                key, first.get("title", ""), first.get("sector", ""),
                first.get("publish_time", ""), first.get("source", ""),
                first.get("link", ""), digest, model, _now_iso(),
            ),
        )
        for chunk, vector in zip(chunks, vectors):
            cursor = self._conn.execute(
                "INSERT INTO chunks(news_key, chunk_index, text, title, sector,"
                " publish_time, source, link, embedding, embed_model)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key, chunk["chunk_index"], chunk["text"], chunk["title"],
                    chunk["sector"], chunk["publish_time"], chunk["source"],
                    chunk["link"], serialize_embedding(vector), model,
                ),
            )
            self._conn.execute(
                "INSERT INTO chunks_fts(rowid, text, news_key, chunk_index)"
                " VALUES (?, ?, ?, ?)",
                (cursor.lastrowid, chunk["text"], key, chunk["chunk_index"]),
            )

    # ---------- 读取与检索 ----------

    def cache_version(self) -> tuple[int, int]:
        # total_changes 覆盖本连接写入，data_version 覆盖其他连接提交。
        return self._conn.total_changes, self._conn.execute('PRAGMA data_version').fetchone()[0]

    def count_news(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM news_docs").fetchone()[0])

    def count_chunks(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def iter_chunks(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT id, news_key, chunk_index, text, title, sector, publish_time,"
            " source, link, embed_model FROM chunks ORDER BY id"
        ).fetchall()
        return [dict(row) for row in rows]

    def search_vector(
        self,
        query_vector: list[float],
        *,
        limit: int = 5,
        sector: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict[str, Any]]:
        """向量余弦检索；元数据过滤在打分之前完成。"""
        if limit <= 0:
            return []
        self._check_dimension(len(query_vector))

        clauses: list[str] = []
        params: list[Any] = []
        if sector:
            clauses.append("sector = ?")
            params.append(sector)
        if date_from:
            clauses.append("publish_time >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("publish_time <= ?")
            params.append(date_to)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            "SELECT id, news_key, chunk_index, text, title, sector, publish_time,"
            f" source, link, embedding FROM chunks {where}",
            params,
        ).fetchall()

        scored: list[dict[str, Any]] = []
        for row in rows:
            vector = deserialize_embedding(row["embedding"])
            score = _cosine(query_vector, vector)
            text = row["text"]
            body = text.split("\n", 1)[1] if "\n" in text else text
            scored.append({
                "id": row["id"],
                "news_key": row["news_key"],
                "chunk_index": row["chunk_index"],
                "title": row["title"],
                "snippet": body[:160],
                "link": row["link"],
                "publish_time": row["publish_time"],
                "sector": row["sector"],
                "source": row["source"],
                "score": score,
            })
        scored.sort(key=lambda r: (-r["score"], r["id"]))
        return scored[:limit]

    def search_keyword(
        self,
        query: str,
        *,
        limit: int = 20,
        sector: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict[str, Any]]:
        """FTS5 trigram 关键词检索（Phase 2 混合检索的 BM25 侧）。

        trigram 要求查询词至少 3 个字符；不足 3 字的词退回 LIKE 子串匹配，
        避免两字关键词静默返回空。多个空格分隔的词按 OR 组合。
        """
        query = query.strip()
        if not query or limit <= 0:
            return []

        filters: list[str] = []
        filter_params: list[Any] = []
        if sector:
            filters.append("c.sector = ?")
            filter_params.append(sector)
        if date_from:
            filters.append("c.publish_time >= ?")
            filter_params.append(date_from)
        if date_to:
            filters.append("c.publish_time <= ?")
            filter_params.append(date_to)
        filter_sql = f" AND {' AND '.join(filters)}" if filters else ""

        terms = [term for term in query.split() if term]
        long_terms = [term for term in terms if len(term) >= 3]
        short_terms = [term for term in terms if len(term) < 3]

        results: list[dict[str, Any]] = []
        if long_terms:
            match = " OR ".join(f'"{term.replace(chr(34), "")}"' for term in long_terms)
            try:
                rows = self._conn.execute(
                    "SELECT c.id, c.news_key, c.chunk_index, c.text, c.title, c.sector,"
                    " c.publish_time, c.source, c.link, bm25(chunks_fts) AS rank"
                    " FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid"
                    f" WHERE chunks_fts MATCH ?{filter_sql} ORDER BY rank LIMIT ?",
                    (match, *filter_params, limit),
                ).fetchall()
                results = [self._keyword_row(row) for row in rows]
            except sqlite3.OperationalError:
                results = []

        if short_terms and len(results) < limit:
            seen = {r["id"] for r in results}
            like_clauses = " OR ".join("c.text LIKE ?" for _ in short_terms)
            params = [f"%{term}%" for term in short_terms]
            rows = self._conn.execute(
                "SELECT c.id, c.news_key, c.chunk_index, c.text, c.title, c.sector,"
                " c.publish_time, c.source, c.link FROM chunks c"
                f" WHERE ({like_clauses}){filter_sql} ORDER BY c.id LIMIT ?",
                (*params, *filter_params, limit),
            ).fetchall()
            for row in rows:
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                results.append(self._keyword_row(row))
                if len(results) >= limit:
                    break
        return results[:limit]

    @staticmethod
    def _keyword_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["score"] = float(data.get("rank", 0.0))
        return data
