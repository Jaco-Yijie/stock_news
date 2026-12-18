import pytest

from agent.metrics import render_markdown, summarize
from rag.cache import QueryCache
from rag.embed import FakeEmbedder
from rag.retrieve import HybridRetriever, IdentityReranker, collect_searches
from rag.store import RagStore


@pytest.fixture
def engine(tmp_path):
    with RagStore(tmp_path / 'index.db') as store:
        # 所有文本向量相同，验证即使余弦为 1 也不会跨主体/范围复用。
        emb = FakeEmbedder(dimension=1)
        store.index_items([{'title': '甲公司利润增长', 'link': 'https://a/1', 'sector': '银行'}], emb)
        yield HybridRetriever(store, emb, cache=QueryCache('semantic'))


def test_exact_semantic_and_metrics(engine):
    events = []
    with collect_searches(events, 'executor'):
        first = engine.search('甲公司利润')
        first[0]['title'] = '改写'
        assert engine.search(' 甲公司利润 ')[0]['title'] == '甲公司利润增长'
    with collect_searches(events, 'digest'):
        assert engine.search('请问甲公司利润？')[0]['title'] == '甲公司利润增长'
    assert [e['cache'] for e in events] == ['miss', 'exact', 'semantic']
    assert 'embed_ms' not in events[1] and 'embed_ms' in events[2]
    assert 'vector_ms' not in events[2]
    result = summarize([{'rag_events': events}], {})
    assert result['rag']['overall']['hit_rate'] == pytest.approx(2/3)
    assert result['rag']['by_source']['digest']['semantic'] == 1
    assert result['rag']['overall']['latency_ms']['rerank']['samples'] == 1
    assert 'RAG 检索' in render_markdown(result)


@pytest.mark.parametrize('query', ['乙公司600001增长10%', '甲公司600002增长10%',
                                   '甲公司600001增长11%', '甲公司600001增长-10%',
                                   '甲公司600001未增长10%', '甲公司600001下降10%'])
def test_finance_guards(engine, query):
    events = []
    with collect_searches(events, 'executor'):
        engine.search('甲公司600001增长10%')
        engine.search(query)
    assert events[-1]['cache'] == 'miss'


def test_scope_and_models(engine):
    events = []
    with collect_searches(events, 'executor'):
        for kwargs in ({}, {'sector': '黄金'}, {'limit': 1}, {'date_from': '2025'}, {'date_to': '2026'}):
            engine.search('利润', **kwargs)
        engine.reranker = IdentityReranker()
        engine.search('利润')
        engine.embedder.model_name = 'other'
        engine.search('利润')
    assert [e['cache'] for e in events] == ['miss'] * 7


def test_invalidate_writes_both_connections(engine):
    assert len(engine.search('利润')) == 1
    engine.store.index_items([{'title': '利润', 'link': 'https://a/2'}], engine.embedder)
    assert len(engine.search('利润')) == 2
    with RagStore(engine.store.path) as other:
        other.index_items([{'title': '新利润', 'link': 'https://a/3'}], engine.embedder)
    assert len(engine.search('利润')) == 3


def test_lru_and_expiry(engine, monkeypatch):
    import rag.cache as cache
    from types import SimpleNamespace
    now = 10
    monkeypatch.setattr(cache, 'time', SimpleNamespace(monotonic=lambda: now))
    engine.cache = QueryCache('exact', capacity=2, ttl=2)
    events = []
    with collect_searches(events, 'executor'):
        for q in ['甲', '乙', '甲', '丙', '乙']:
            engine.search(q)
        now += 2
        engine.search('乙')
    assert [e['cache'] for e in events] == ['miss', 'miss', 'exact', 'miss', 'miss', 'miss']


def test_off_and_failure(engine, monkeypatch):
    monkeypatch.setenv('RAG_CACHE_MODE', 'off')
    engine.cache = QueryCache.from_env()
    events = []
    with collect_searches(events, 'executor'):
        engine.search('利润')
        engine.search('利润')
        engine.embedder = FakeEmbedder(dimension=2)
        with pytest.raises(ValueError):
            engine.search('利润')
    result = summarize([{'rag_events': events}], {})['rag']['overall']
    assert result['off'] == 2 and result['failed'] == 1 and result['hit_rate'] is None


def test_below_threshold(engine):
    cache = QueryCache('semantic')
    cache.put(((), '利润'), [1, 0], [{'id': 1}])
    assert cache.semantic(((), '请问利润？'), [0, 1]) is None
