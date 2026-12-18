"""With a configured real provider, measure the same search observation in two encodings.

The model does not decide when to search: we reuse a single local tool result for
both prompts to isolate context size. No digest or Telegram action is executed.
"""
from __future__ import annotations

import argparse
import json

from agent.eval import load_candidates
from agent.graph import DECISION_TEMPERATURE, _search_observation, _tool_docs
from agent.prompts import executor_system_prompt, executor_user_prompt
from llm_provider import load_llm_verifier_from_env
from tools import call_tool


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', default='data/gold_candidates.jsonl')
    parser.add_argument('--sector', default='创新药')
    parser.add_argument('--query', default='创新药 临床 受理')
    args = parser.parse_args()
    snapshot = load_candidates(args.replay)
    if args.sector not in snapshot:
        parser.error('板块不在快照中')
    llm, reason = load_llm_verifier_from_env()
    if llm is None:
        parser.error(reason)
    result = call_tool('search_news', {'query': args.query, 'sector': args.sector, 'limit': 5})
    if result.get('error') or not result.get('items'):
        parser.error(result.get('error') or '未检索到片段')
    candidates = [{'id': f'n{i}', 'title': row.get('标题', ''), 'summary': row.get('新闻内容', '')}
                  for i, row in enumerate(snapshot[args.sector])]
    system = executor_system_prompt(_tool_docs(), 1)
    user = executor_user_prompt(args.sector, candidates)
    prefix = '\n\n已获得的工具结果：\n[search_news] '
    observations = {'without_tool': '', 'standard': prefix + json.dumps(result, ensure_ascii=False)[:800],
                    'compact': prefix + _search_observation(result['items'])}
    report = {'model': llm.model, 'sector': args.sector, 'query': args.query,
              'retrieved_items': len(result['items']), 'requests': {}}
    for label, observation in observations.items():
        llm.complete(system, user + observation, temperature=DECISION_TEMPERATURE)
        entry = llm.recorder.records[-1]
        if not entry.ok or not entry.prompt_tokens:
            parser.error(f'{label} 没有有效输入用量')
        report['requests'][label] = {'prompt_tokens': entry.prompt_tokens,
                                     'completion_tokens': entry.completion_tokens,
                                     'latency_ms': entry.latency_ms}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
