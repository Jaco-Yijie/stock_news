"""成本与延迟报告：读取 trace JSONL，汇总 token、成本、P50/P95、工具耗时与重试率。

Phase 0 埋点的消费端。trace 由 `agent.run_agent` 写入：
- 板块级：`llm_calls` / `prompt_tokens` / `completion_tokens` / `llm_latency_ms` /
  `llm_retries` / `llm_model` / `e2e_latency_ms` / `tool_calls`
- 调用级：`llm_call_log`（每次 LLM 调用的 token、耗时、是否重试、是否成功）

兼容旧 trace：没有 `llm_call_log` 时用板块级汇总还原平均 token 与重试率，
中位数留空（不拿平均值伪造中位数）。

CLI：
    python -m agent.metrics --trace agent_trace.jsonl
    python -m agent.metrics --trace trace.jsonl --pipeline full --json-out metrics.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from paths import DATA_DIR

PRICES_PATH = DATA_DIR / "model_prices.json"


# ---------- 读取 ----------

def load_trace(paths: str | Path | Iterable[str | Path]) -> list[dict[str, Any]]:
    """读取一个或多个 trace JSONL；格式错误直接报错，不静默跳过。"""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    records: list[dict[str, Any]] = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} 第 {number} 行不是合法 JSON") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"{path} 第 {number} 行必须是 JSON 对象")
                records.append(record)
    return records


def load_prices(path: str | Path = PRICES_PATH) -> dict[str, Any]:
    """读取模型价格表（元 / 千 token）。价格缺失必须显式报错，不能静默算 0。"""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"价格表不存在：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"价格表不是合法 JSON：{path}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        raise ValueError(f"价格表缺少 models 对象：{path}")
    for model, price in data["models"].items():
        if not isinstance(price, dict):
            raise ValueError(f"价格表 {model} 的条目必须是对象")
        for field in ("prompt", "completion"):
            value = price.get(field)
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"价格表 {model}.{field} 必须是非负数字")
    if not isinstance(data.get("currency"), str) or not data["currency"]:
        raise ValueError(f"价格表缺少 currency：{path}")
    return data


def filter_records(
    records: Iterable[dict[str, Any]],
    *,
    pipeline: str | None = None,
    date: str | None = None,
) -> list[dict[str, Any]]:
    out = list(records)
    if pipeline is not None:
        out = [r for r in out if (r.get("pipeline") or "full") == pipeline]
    if date is not None:
        out = [r for r in out if r.get("date") == date]
    return out


# ---------- 统计 ----------

def percentile(values: Iterable[float], q: float) -> float | None:
    """线性插值分位数（与 numpy.percentile 默认一致）；空序列返回 None。"""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * max(0.0, min(100.0, q)) / 100.0
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = pos - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _distribution(values: Iterable[float]) -> dict[str, Any]:
    ordered = [float(v) for v in values]
    if not ordered:
        return {"samples": 0, "avg": None, "p50": None, "p95": None}
    return {
        "samples": len(ordered),
        "avg": sum(ordered) / len(ordered),
        "p50": percentile(ordered, 50),
        "p95": percentile(ordered, 95),
    }


def _price_of(prices: dict[str, Any], model: str | None) -> dict[str, float] | None:
    if not model:
        return None
    price = prices.get("models", {}).get(model)
    if not isinstance(price, dict):
        return None
    return {"prompt": float(price["prompt"]), "completion": float(price["completion"])}


def summarize_rag(events: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [e for e in events if e.get('ok')]
    counts = {mode: sum(e['cache'] == mode for e in ok)
              for mode in ('off', 'miss', 'exact', 'semantic')}
    eligible = len(ok) - counts['off']
    hits = counts['exact'] + counts['semantic']
    return {
        'calls': len(events), 'failed': len(events) - len(ok), **counts,
        'hit_rate': hits / eligible if eligible else None,
        'latency_ms': {stage: _distribution(e[stage + '_ms'] for e in ok if stage + '_ms' in e)
                       for stage in ('total', 'exact', 'semantic', 'embed', 'vector', 'keyword', 'rrf', 'rerank')},
    }


def _digest_usage(records: list[dict[str, Any]], prices: dict[str, Any]) -> dict[str, Any]:
    entries = [e for r in records for e in r.get('digest_llm_call_log') or []]
    cost = 0.0
    unpriced = set()
    for entry in entries:
        model = entry.get('model')
        price = _price_of(prices, model)
        if price is None:
            unpriced.add(model or 'unknown')
        else:
            cost += (entry['prompt_tokens'] * price['prompt']
                     + entry['completion_tokens'] * price['completion']) / 1000
    return {
        'calls': len(entries), 'failed': sum(not e.get('ok') for e in entries),
        'generated': sum(bool(r.get('digest')) for r in records),
        'prompt_tokens': sum(e['prompt_tokens'] for e in entries),
        'completion_tokens': sum(e['completion_tokens'] for e in entries),
        'cost': cost, 'unpriced_models': sorted(unpriced),
        'latency_ms': _distribution(r['digest_latency_ms'] for r in records
                                    if r.get('digest_latency_ms') is not None),
    }


def summarize(records: list[dict[str, Any]], prices: dict[str, Any]) -> dict[str, Any]:
    """把 trace 记录汇总成一份可复现的成本/延迟报告。"""
    records = list(records)
    sectors = len(records)

    log_entries: list[dict[str, Any]] = []
    for record in records:
        model = record.get("llm_model")
        for entry in record.get("llm_call_log") or []:
            if isinstance(entry, dict):
                log_entries.append({**entry, "model": entry.get("model") or model})

    aggregate_calls = sum(int(r.get("llm_calls") or 0) for r in records)
    calls = len(log_entries) if log_entries else aggregate_calls

    if log_entries:
        prompt_values = [int(e.get("prompt_tokens") or 0) for e in log_entries]
        completion_values = [int(e.get("completion_tokens") or 0) for e in log_entries]
        retried = sum(1 for e in log_entries if e.get("retried"))
    else:
        prompt_values = []
        completion_values = []
        retried = sum(int(r.get("llm_retries") or 0) for r in records)

    prompt_total = sum(prompt_values) if log_entries else sum(
        int(r.get("prompt_tokens") or 0) for r in records
    )
    completion_total = sum(completion_values) if log_entries else sum(
        int(r.get("completion_tokens") or 0) for r in records
    )
    prompt_avg = prompt_total / calls if calls else 0.0
    completion_avg = completion_total / calls if calls else 0.0

    cost_total = 0.0
    by_model: dict[str, dict[str, Any]] = {}
    unpriced: set[str] = set()
    if log_entries:
        cost_units = [
            (e.get("model"), int(e.get("prompt_tokens") or 0),
             int(e.get("completion_tokens") or 0), 1)
            for e in log_entries
        ]
    else:
        cost_units = [
            (r.get("llm_model"), int(r.get("prompt_tokens") or 0),
             int(r.get("completion_tokens") or 0), int(r.get("llm_calls") or 0))
            for r in records if int(r.get("llm_calls") or 0) > 0
        ]
    for model, prompt_tokens, completion_tokens, call_count in cost_units:
        price = _price_of(prices, model)
        if price is None:
            unpriced.add(str(model or "unknown"))
            continue
        cost = (
            prompt_tokens / 1000.0 * price["prompt"]
            + completion_tokens / 1000.0 * price["completion"]
        )
        cost_total += cost
        entry = by_model.setdefault(model, {"calls": 0, "cost": 0.0})
        entry["calls"] += call_count
        entry["cost"] += cost

    if log_entries:
        llm_latencies = [int(e.get("latency_ms") or 0) for e in log_entries]
    else:
        llm_latencies = [
            int(r.get("llm_latency_ms") or 0)
            for r in records if int(r.get("llm_calls") or 0) > 0
        ]
    e2e_latencies = [
        int(r["e2e_latency_ms"]) for r in records if r.get("e2e_latency_ms") is not None
    ]

    tool_latencies: list[int] = []
    tools: dict[str, list[int]] = defaultdict(list)
    for record in records:
        for call in record.get("tool_calls") or []:
            if not isinstance(call, dict) or call.get("latency_ms") is None:
                continue
            latency = int(call["latency_ms"])
            tool_latencies.append(latency)
            tools[str(call.get("tool") or "unknown")].append(latency)

    events = [e for record in records for e in record.get('rag_events') or []]
    digest = _digest_usage(records, prices)
    return {
        'digest': digest,
        'decision_and_digest_cost': cost_total + digest['cost'],
        'rag': {
            'overall': summarize_rag(events),
            'by_source': {source: summarize_rag([e for e in events if e['source'] == source])
                          for source in sorted({e['source'] for e in events})},
            'search_prompt_delta': _distribution(e['search_prompt_delta'] for e in log_entries
                                                 if 'search_prompt_delta' in e),
        },
        "samples": {
            "sectors": sectors,
            "llm_calls": calls,
            "tool_calls": len(tool_latencies),
        },
        "llm": {
            "calls": calls,
            "prompt_tokens": {
                "total": prompt_total,
                "avg_per_call": prompt_avg,
                "median_per_call": percentile(prompt_values, 50) if log_entries else None,
            },
            "completion_tokens": {
                "total": completion_total,
                "avg_per_call": completion_avg,
                "median_per_call": percentile(completion_values, 50) if log_entries else None,
            },
            "retried_calls": retried,
            "retry_rate": retried / calls if calls else 0.0,
            "latency_ms": _distribution(llm_latencies),
        },
        "cost": {
            "currency": prices.get("currency", ""),
            "total": cost_total,
            "per_call_avg": cost_total / calls if calls else 0.0,
            "per_sector_avg": cost_total / sectors if sectors else 0.0,
            "by_model": {
                model: {"calls": entry["calls"], "cost": entry["cost"]}
                for model, entry in sorted(by_model.items())
            },
            "unpriced_models": sorted(unpriced),
        },
        "latency_ms": {
            "end_to_end": _distribution(e2e_latencies),
            "decision_end_to_end": _distribution(r['decision_e2e_latency_ms'] for r in records
                                                  if r.get('decision_e2e_latency_ms') is not None),
            "tool": _distribution(tool_latencies),
            "by_tool": {
                name: {"calls": len(values), **_distribution(values)}
                for name, values in sorted(tools.items())
            },
        },
    }


# ---------- 渲染 ----------

def _fmt(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render_markdown(summary: dict[str, Any]) -> str:
    s = summary["samples"]
    llm = summary["llm"]
    cost = summary["cost"]
    latency = summary["latency_ms"]
    lines = [
        "# 成本与延迟报告",
        "",
        f"- 板块记录 {s['sectors']} 条，LLM 调用 {s['llm_calls']} 次，工具调用 {s['tool_calls']} 次",
        "",
        "## LLM token 与重试",
        "",
        "| 指标 | 实测 |",
        "|---|---:|",
        f"| 单次调用 Prompt token（平均 / 中位） | "
        f"{_fmt(llm['prompt_tokens']['avg_per_call'], 1)} / "
        f"{_fmt(llm['prompt_tokens']['median_per_call'], 1)} |",
        f"| 单次调用 Completion token（平均 / 中位） | "
        f"{_fmt(llm['completion_tokens']['avg_per_call'], 1)} / "
        f"{_fmt(llm['completion_tokens']['median_per_call'], 1)} |",
        f"| Prompt token 合计 | {llm['prompt_tokens']['total']} |",
        f"| Completion token 合计 | {llm['completion_tokens']['total']} |",
        f"| LLM 调用耗时 P50 / P95 (ms) | "
        f"{_fmt(llm['latency_ms']['p50'], 0)} / {_fmt(llm['latency_ms']['p95'], 0)} |",
        f"| 重试次数 / 重试率 | {llm['retried_calls']} / {llm['retry_rate'] * 100:.2f}% |",
        "",
        "## 成本（价格单位见 data/model_prices.json）",
        "",
        "| 指标 | 实测 |",
        "|---|---:|",
        f"| 币种 | {cost['currency']} |",
        f"| 合计成本 | {cost['total']:.4f} |",
        f"| 单次 LLM 调用平均成本 | {cost['per_call_avg']:.6f} |",
        f"| 单板块平均成本 | {cost['per_sector_avg']:.4f} |",
        "",
    ]
    if cost["by_model"]:
        lines += ["| 模型 | 调用 | 成本 |", "|---|---:|---:|"]
        for model, entry in cost["by_model"].items():
            lines.append(f"| {model} | {entry['calls']} | {entry['cost']:.4f} |")
        lines.append("")
    if cost["unpriced_models"]:
        lines += [
            "> 未定价模型（未计入成本）：" + "、".join(cost["unpriced_models"]),
            "",
        ]
    e2e = latency["end_to_end"]
    tool = latency["tool"]
    lines += [
        "## 延迟分布（ms）",
        "",
        "| 范围 | 样本 | 平均 | P50 | P95 |",
        "|---|---:|---:|---:|---:|",
        f"| 端到端（单板块） | {e2e['samples']} | {_fmt(e2e['avg'], 0)} | "
        f"{_fmt(e2e['p50'], 0)} | {_fmt(e2e['p95'], 0)} |",
        f"| 工具调用 | {tool['samples']} | {_fmt(tool['avg'], 0)} | "
        f"{_fmt(tool['p50'], 0)} | {_fmt(tool['p95'], 0)} |",
        "",
    ]
    if latency["by_tool"]:
        lines += ["| 工具 | 调用 | 平均 | P50 | P95 |", "|---|---:|---:|---:|---:|"]
        for name, entry in latency["by_tool"].items():
            lines.append(
                f"| {name} | {entry['calls']} | {_fmt(entry['avg'], 1)} | "
                f"{_fmt(entry['p50'], 1)} | {_fmt(entry['p95'], 1)} |"
            )
        lines.append("")
    digest = summary.get('digest')
    if digest and (digest['latency_ms']['samples'] or digest['generated']):
        dist = digest['latency_ms']
        lines += [
            '## 日报用量（与决策分开计）', '',
            f"- 日报 {digest['generated']} 份；已记录 LLM 调用 {digest['calls']} 次（失败 {digest['failed']} 次）",
            f"- Prompt / Completion token：{digest['prompt_tokens']} / {digest['completion_tokens']}" if digest['calls']
            else '- 日报没有可计费的用量记录（旧 trace 或未配置 recorder）',
            f"- 日报生成工具 P50 / P95：{_fmt(dist['p50'], 0)} / {_fmt(dist['p95'], 0)} ms",
        ]
        if digest['calls']:
            lines.append(f"- 日报调用参考成本 {digest['cost']:.4f} {cost['currency']}；"
                         f"决策 + 日报调用合计 {summary['decision_and_digest_cost']:.4f} {cost['currency']}")
            if digest['unpriced_models']:
                lines.append('> 日报未定价模型（未计入成本）：' + '、'.join(digest['unpriced_models']))
        lines.append('')
    rag = summary.get('rag')
    if rag and (rag['overall']['calls'] or rag['search_prompt_delta']['samples']):
        lines += ['## RAG 检索（成功请求计时，未执行的阶段不计样本）', '',
                  '| 来源 | 请求 | 失败 | 关闭 | 未命中 | L1 | L2 | 命中率 | P95 ms |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, row in rag['by_source'].items():
            rate = '—' if row['hit_rate'] is None else f"{row['hit_rate']:.2%}"
            lines.append(f"| {name} | {row['calls']} | {row['failed']} | {row['off']} | {row['miss']} | "
                         f"{row['exact']} | {row['semantic']} | {rate} | {_fmt(row['latency_ms']['total']['p95'], 3)} |")
        lines += ['', '| 环节 | 样本 | P50 ms | P95 ms |', '|---|---:|---:|---:|']
        for stage, dist in rag['overall']['latency_ms'].items():
            lines.append(f"| {stage} | {dist['samples']} | {_fmt(dist['p50'], 3)} | {_fmt(dist['p95'], 3)} |")
        delta = rag['search_prompt_delta']
        lines += ['', f"search_news 后相邻决策轮 Prompt token 平均增量：{_fmt(delta['avg'])}（{delta['samples']} 对）", '']
    return "\n".join(lines)


# ---------- CLI ----------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 trace 汇总成本与延迟")
    parser.add_argument("--trace", nargs="+", required=True, help="trace JSONL 文件")
    parser.add_argument("--prices", default=str(PRICES_PATH), help="模型价格表")
    parser.add_argument("--pipeline", default=None, help="只统计该消融档位")
    parser.add_argument("--date", default=None, help="只统计该运行日期")
    parser.add_argument("--json-out", default=None, help="同时写出 JSON 报告")
    args = parser.parse_args(argv)

    try:
        prices = load_prices(args.prices)
        records = filter_records(
            load_trace(args.trace), pipeline=args.pipeline, date=args.date
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    summary = summarize(records, prices)
    print(render_markdown(summary))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
