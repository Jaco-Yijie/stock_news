"""rag/embed.py 测试：fake embedder 确定性、向量序列化、模型装配。"""
from __future__ import annotations

import math

import pytest

from rag import embed as em


def test_fake_embedder_is_deterministic_and_normalized():
    embedder = em.FakeEmbedder(dimension=16)
    first = embedder.embed_texts(["半导体设备板块震荡拉升"])
    second = embedder.embed_texts(["半导体设备板块震荡拉升"])

    assert first == second
    assert len(first[0]) == 16
    norm = math.sqrt(sum(x * x for x in first[0]))
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_fake_embedder_distinguishes_texts_and_batches_match_single():
    embedder = em.FakeEmbedder(dimension=16)
    batch = embedder.embed_texts(["芯片量产", "天气晴朗"])
    assert batch[0] != batch[1]
    assert embedder.embed_texts(["芯片量产"])[0] == batch[0]


def test_fake_embedder_empty_input():
    embedder = em.FakeEmbedder(dimension=8)
    assert embedder.embed_texts([]) == []


def test_embedding_serialization_round_trip():
    vector = [0.5, -0.25, 0.125]
    blob = em.serialize_embedding(vector)
    assert isinstance(blob, bytes)
    restored = em.deserialize_embedding(blob)
    assert restored == pytest.approx(vector)


def test_get_embedder_fake_mode(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_EMBEDDER", "fake")
    embedder = em.get_embedder()
    assert isinstance(embedder, em.FakeEmbedder)


def test_get_embedder_unknown_mode_raises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_EMBEDDER", "unknown-mode")
    with pytest.raises(ValueError, match="RAG_EMBEDDER"):
        em.get_embedder()


def test_bge_embedder_missing_dependency_raises_clear_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(em, "_import_sentence_transformers", lambda: None)
    embedder = em.BGE_M3Embedder()
    with pytest.raises(em.EmbedderUnavailableError, match="sentence-transformers"):
        embedder.embed_texts(["测试"])


def test_local_bge_path_preserves_model_identity(monkeypatch, tmp_path):
    from types import SimpleNamespace

    module = SimpleNamespace(SentenceTransformer=lambda path, **kw: (path, kw))
    monkeypatch.setattr(em, "_import_sentence_transformers", lambda: module)
    monkeypatch.setenv("RAG_BGE_M3_PATH", str(tmp_path))
    embedder = em.BGE_M3Embedder()
    assert embedder._load() == (str(tmp_path), {"local_files_only": True})
    assert embedder.model_name == em.DEFAULT_MODEL_NAME
