"""嵌入接口：BGE-M3 本地模型 + 测试用确定性 fake embedder。

CI 不下载模型：测试通过 `RAG_EMBEDDER=fake` 或直接注入 FakeEmbedder。
生产环境 `RAG_EMBEDDER=bge-m3`（默认），依赖 `sentence-transformers`；
缺依赖时抛出 EmbedderUnavailableError，调用方决定降级或跳过。
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import struct
from typing import Protocol, runtime_checkable

DEFAULT_EMBEDDER = "bge-m3"
DEFAULT_MODEL_NAME = "BAAI/bge-m3"
_FAKE_TOKEN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


class EmbedderUnavailableError(RuntimeError):
    """嵌入模型依赖缺失或无法加载。"""


@runtime_checkable
class Embedder(Protocol):
    model_name: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class FakeEmbedder:
    """确定性哈希嵌入：同文本必得同向量，测试与离线 CI 用，不代表语义质量。"""

    def __init__(self, dimension: int = 32, model_name: str = "fake-hash") -> None:
        if dimension <= 0:
            raise ValueError("dimension 必须为正")
        self.dimension = dimension
        self.model_name = model_name

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = _FAKE_TOKEN.findall(text.casefold())
        if not tokens:
            tokens = [text]
        for token in tokens:
            digest = hashlib.sha1(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [x / norm for x in vector]


def _import_sentence_transformers():
    try:
        import sentence_transformers  # type: ignore
    except ImportError:
        return None
    return sentence_transformers


class BGE_M3Embedder:
    """本地 BGE-M3 嵌入，首次调用时惰性加载模型。"""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        module = _import_sentence_transformers()
        if module is None:
            raise EmbedderUnavailableError(
                "缺少 sentence-transformers，无法加载 BGE-M3；"
                "请安装 sentence-transformers，或设置 RAG_EMBEDDER=fake 仅用于测试"
            )
        local_path = os.getenv("RAG_BGE_M3_PATH", "").strip()
        if local_path and self.model_name == DEFAULT_MODEL_NAME:
            self._model = module.SentenceTransformer(local_path, local_files_only=True)
        else:
            self._model = module.SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(texts, normalize_embeddings=True, batch_size=16)
        return [[float(x) for x in vector] for vector in vectors]


def serialize_embedding(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *(float(x) for x in vector))


def deserialize_embedding(blob: bytes) -> list[float]:
    if len(blob) % 4 != 0:
        raise ValueError("向量字节长度必须是 4 的倍数")
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def get_embedder() -> Embedder:
    """按 RAG_EMBEDDER 环境变量装配嵌入器：bge-m3（默认）或 fake。"""
    mode = os.environ.get("RAG_EMBEDDER", DEFAULT_EMBEDDER).strip().casefold()
    if mode in ("fake", "hash", "hashing"):
        return FakeEmbedder()
    if mode in ("bge-m3", "bge_m3", "bge"):
        return BGE_M3Embedder()
    raise ValueError(f"未知的 RAG_EMBEDDER：{mode}（可选 bge-m3 / fake）")
