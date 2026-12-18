import json

import pytest

from agent.compare_runs import paired_delta, summarize_replay


def test_only_fresh_predictions_are_used(tmp_path):
    item = {'title': '芯片', 'link': 'https://example.com/1'}
    gold = [{**item, 'sector': '芯片', 'gold': 'keep', 'agent_kept': False}]
    trace = tmp_path / 'trace.jsonl'
    record = {
        'date': '2026-12-15', 'sector': '芯片', 'pipeline': 'full', 'replay': True,
        'decisions_only': True, 'prompt_profile': 'compact', 'llm_model': 'test',
        'llm_calls': 1, 'candidate_items': [item], 'agent_selected': [item], 'rules_selected': [],
    }
    trace.write_text(json.dumps(record), encoding='utf-8')
    report, fresh = summarize_replay(trace, gold, {})
    assert report['quality']['f1'] == 1
    assert report['prompt_profile'] == 'compact'
    assert paired_delta(gold, fresh)['improved'] == 1

    record['agent_fallback'] = True
    trace.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises(ValueError, match='覆盖不足'):
        summarize_replay(trace, gold, {})


def test_refuses_different_candidate_sets():
    item = {'sector': '银行', 'gold': 'drop', 'agent_kept': False}
    with pytest.raises(ValueError, match='不同候选'):
        paired_delta([dict(item, title='一')], [dict(item, title='二')])
