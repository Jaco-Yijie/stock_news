"""Compare fresh decision replays on identical gold items, without frozen predictions."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from agent.eval import evaluate, gate_replay_rows, item_key, load_gold, mcnemar
from agent.metrics import load_prices, load_trace, summarize


def summarize_replay(path: str | Path, gold: list[dict], prices: dict) -> tuple[dict, list[dict]]:
    trace = load_trace(path)
    if not trace:
        raise ValueError(f'{path}: trace 为空')
    pipelines = {row.get('pipeline', 'full') for row in trace}
    # 较早的纯决策 trace 没显式字段；仅用于本次阶段的同口径历史复测。
    modes = {row.get('decisions_only', not bool(row.get('digest'))) for row in trace}
    if (len(pipelines) != 1 or len(modes) != 1 or len({r['sector'] for r in trace}) != len(trace)
            or len({r.get('date') for r in trace}) != 1
            or len({r.get('prompt_profile', 'standard') for r in trace}) != 1):
        raise ValueError(f'{path}: 一个 trace 文件只能包含一次单一档位的重放')
    pipeline = pipelines.pop()
    indexed = {(pipeline, r['sector']): r for r in trace}
    fresh = gate_replay_rows(gold, indexed, pipeline=pipeline, require_agent=True)
    scores = evaluate(fresh)
    result = {
        'pipeline': pipeline, 'prompt_profile': trace[0].get('prompt_profile', 'standard'),
        'snapshot_sha256': sha256(json.dumps({r['sector']: r['candidate_items'] for r in trace},
                                              sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        'quality': scores['sides']['agent'], 'by_sector': scores['by_sector'],
        'metrics': summarize(trace, prices),
        'decisions_only': modes.pop(),
        'models': sorted({r['llm_model'] for r in trace if r.get('llm_model')}),
        'date': trace[0].get('date'),
    }
    return result, fresh


def paired_delta(baseline: list[dict], trial: list[dict]) -> dict:
    def correct(rows):
        return {(row['sector'], item_key(row)): row['agent_kept'] == (row['gold'] == 'keep')
                for row in rows if row.get('gold') in ('keep', 'drop')}

    left, right = correct(baseline), correct(trial)
    if left.keys() != right.keys():
        raise ValueError('不能比较不同候选集')
    improved = sum(not left[key] and right[key] for key in left)
    degraded = sum(left[key] and not right[key] for key in left)
    return {'improved': improved, 'degraded': degraded,
            'mcnemar': mcnemar(agent_correct=improved, rules_correct=degraded)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', default='data/gold_set.jsonl')
    parser.add_argument('--sector', help='只比较该板块的两次重放')
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--trial', required=True)
    parser.add_argument('--min-f1', type=float, default=0.90)
    parser.add_argument('--max-f1-drop', type=float, default=0.01)
    args = parser.parse_args()
    gold = load_gold(args.gold)
    if args.sector:
        gold = [row for row in gold if row['sector'] == args.sector]
    if not gold:
        parser.error('没有匹配的 gold 样本')
    prices = load_prices()
    try:
        baseline, a = summarize_replay(args.baseline, gold, prices)
        trial, b = summarize_replay(args.trial, gold, prices)
        paired = paired_delta(a, b)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if (baseline['decisions_only'] != trial['decisions_only']
            or not baseline['models'] or baseline['models'] != trial['models']
            or baseline['date'] != trial['date']):
        parser.error('必须在同一模型、相同重放日期与口径下对照')
    if baseline['snapshot_sha256'] != trial['snapshot_sha256']:
        parser.error('两次重放的候选快照不同；板块对照应分别重放同一板块')
    delta = trial['quality']['f1'] - baseline['quality']['f1']
    passed = trial['quality']['f1'] >= args.min_f1 and delta >= -args.max_f1_drop
    print(json.dumps({'baseline': baseline, 'trial': trial, 'delta_f1': delta,
                      'paired': paired, 'quality_gate_passed': passed}, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
