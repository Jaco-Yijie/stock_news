"""离线检索对照：模型预热、缓存冷启动、重复与近重复查询分开计量。"""
import argparse
import json
from pathlib import Path

from agent.eval import build_retrieval_retriever, evaluate_retrieval, load_retrieval_eval
from agent.metrics import summarize_rag
from rag.cache import QueryCache
from rag.retrieve import collect_searches


def benchmark(retriever, rows):
    near = [{**row, 'query': '请问' + row['query'] + '？'} for row in rows]
    retriever.cache = QueryCache('off')
    # 不同长度的输入可能触发不同的设备编译路径，完整预热两种查询。
    evaluate_retrieval(rows + near, retriever)
    report = {}
    references = {}

    def run(name, cases):
        events = []
        rankings = []

        class RecordingRetriever:
            def search(self, query, **kwargs):
                hits = retriever.search(query, **kwargs)
                rankings.append([hit['id'] for hit in hits])
                return hits

        with collect_searches(events, name):
            quality = evaluate_retrieval(cases, RecordingRetriever())['aggregate']
        reference = references.setdefault('near' if cases is near else 'original', rankings)
        changed = sum(a != b for a, b in zip(reference, rankings, strict=True))
        report[name] = {**quality, **summarize_rag(events), 'changed_top5': changed}

    run('off', rows)
    run('near_off', near)
    for mode in ('exact', 'semantic'):
        retriever.cache = QueryCache(mode)
        run(mode + '_cold', rows)
        run(mode + '_hot', rows)
        run(mode + '_near', near)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, help='已有 BGE-M3 索引；省略时使用内存 fake 索引')
    args = parser.parse_args()
    if args.index and not args.index.is_file():
        parser.error('索引不存在')
    retriever = build_retrieval_retriever(index_path=args.index,
                                          embedder_name='bge-m3' if args.index else 'fake')
    with retriever.store:
        report = benchmark(retriever, load_retrieval_eval())
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
