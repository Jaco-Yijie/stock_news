"""agent/metrics.py 测试：token、成本、端到端 P50/P95、工具耗时与重试率。"""
from __future__ import annotations

import json

import pytest

from agent import metrics as m


def _record(**overrides):
    base = {
        "date": "2026-12-15",
        "sector": "半导体芯片",
        "pipeline": "full",
        "llm_calls": 2,
        "prompt_tokens": 300,
        "completion_tokens": 100,
        "llm_latency_ms": 1000,
        "llm_retries": 1,
        "llm_model": "m1",
        "e2e_latency_ms": 2000,
        "tool_calls": [
            {"tool": "classify_news", "ok": True, "latency_ms": 50},
            {"tool": "search_history", "ok": True, "latency_ms": 150},
        ],
        "llm_call_log": [
            {"operation": "complete", "prompt_tokens": 100, "completion_tokens": 40,
             "latency_ms": 400, "retried": False, "ok": True},
            {"operation": "complete", "prompt_tokens": 200, "completion_tokens": 60,
             "latency_ms": 600, "retried": True, "ok": True},
        ],
    }
    base.update(overrides)
    return base


def _prices(models=None):
    return {
        "currency": "CNY",
        "unit": "per_1k_tokens",
        "models": models if models is not None else {
            "m1": {"prompt": 1.0, "completion": 2.0},
        },
    }


def _records():
    second = _record(
        sector="创新药",
        llm_calls=1,
        prompt_tokens=300,
        completion_tokens=20,
        llm_latency_ms=900,
        llm_retries=0,
        e2e_latency_ms=4000,
        tool_calls=[{"tool": "classify_news", "ok": True, "latency_ms": 100}],
        llm_call_log=[
            {"operation": "complete", "prompt_tokens": 300, "completion_tokens": 20,
             "latency_ms": 900, "retried": False, "ok": True},
        ],
    )
    return [_record(), second]


# ---------- 分位数 ----------

def test_percentile_uses_linear_interpolation():
    values = [100, 200, 300, 400]
    assert m.percentile(values, 0) == 100
    assert m.percentile(values, 50) == 250
    assert m.percentile(values, 95) == 385
    assert m.percentile(values, 100) == 400


def test_percentile_handles_single_value_and_empty():
    assert m.percentile([42], 95) == 42
    assert m.percentile([], 50) is None


# ---------- 汇总 ----------

def test_summarize_tokens_cost_latency_and_retry():
    summary = m.summarize(_records(), _prices())

    llm = summary["llm"]
    assert llm["calls"] == 3
    assert llm["prompt_tokens"] == {"total": 600, "avg_per_call": 200.0, "median_per_call": 200.0}
    assert llm["completion_tokens"] == {"total": 120, "avg_per_call": 40.0, "median_per_call": 40.0}
    assert llm["retried_calls"] == 1
    assert llm["retry_rate"] == pytest.approx(1 / 3)
    assert llm["latency_ms"]["p50"] == 600
    assert llm["latency_ms"]["p95"] == pytest.approx(870)

    latency = summary["latency_ms"]
    assert latency["end_to_end"]["p50"] == 3000
    assert latency["end_to_end"]["p95"] == pytest.approx(3900)
    assert latency["end_to_end"]["samples"] == 2
    assert latency["tool"]["p50"] == 100
    assert latency["tool"]["p95"] == pytest.approx(145)
    assert latency["tool"]["samples"] == 3
    classify = latency["by_tool"]["classify_news"]
    assert classify["calls"] == 2
    assert classify["avg"] == pytest.approx(75)
    assert classify["p95"] == pytest.approx(97.5)
    assert latency["by_tool"]["search_history"]["calls"] == 1
    assert latency["by_tool"]["search_history"]["p50"] == 150

    cost = summary["cost"]
    assert cost["currency"] == "CNY"
    assert cost["total"] == pytest.approx(0.6 + 0.24)
    assert cost["per_call_avg"] == pytest.approx(0.28)
    assert cost["per_sector_avg"] == pytest.approx(0.42)
    assert cost["by_model"]["m1"]["cost"] == pytest.approx(0.84)
    assert cost["unpriced_models"] == []


def test_digest_usage_separate_from_decision_and_reported_in_total():
    digest = {'model': 'm1', 'prompt_tokens': 80, 'completion_tokens': 10, 'ok': True}
    summary = m.summarize([_record(digest='内容[1]', digest_latency_ms=500,
                                   digest_llm_call_log=[digest], decision_e2e_latency_ms=1500)], _prices())
    assert summary['llm']['calls'] == 2
    assert summary['cost']['total'] == pytest.approx(0.5)
    assert summary['digest']['calls'] == summary['digest']['generated'] == 1
    assert summary['digest']['cost'] == pytest.approx(.1)
    assert summary['decision_and_digest_cost'] == pytest.approx(.6)
    assert summary['latency_ms']['decision_end_to_end']['p95'] == 1500
    assert '0.6000 CNY' in m.render_markdown(summary)


def test_unknown_model_is_reported_not_silently_zero_priced():
    summary = m.summarize(_records(), _prices({}))

    assert summary["cost"]["total"] == 0.0
    assert set(summary["cost"]["unpriced_models"]) == {"m1"}


def test_falls_back_to_sector_aggregates_without_call_log():
    """旧 trace 只有板块级汇总：平均值可由 total/calls 还原，中位数如实留空。"""
    records = [_record(llm_call_log=[], llm_calls=2, prompt_tokens=100, completion_tokens=20)]
    summary = m.summarize(records, _prices())

    llm = summary["llm"]
    assert llm["calls"] == 2
    assert llm["prompt_tokens"]["avg_per_call"] == 50.0
    assert llm["prompt_tokens"]["median_per_call"] is None
    assert llm["completion_tokens"]["avg_per_call"] == 10.0
    assert llm["retry_rate"] == pytest.approx(0.5)


def test_empty_trace_returns_zeroed_summary():
    summary = m.summarize([], _prices())

    assert summary["samples"]["sectors"] == 0
    assert summary["llm"]["calls"] == 0
    assert summary["llm"]["retry_rate"] == 0.0
    assert summary["latency_ms"]["end_to_end"]["p50"] is None
    assert summary["cost"]["total"] == 0.0


def test_filter_records_by_pipeline():
    records = [_record(), _record(pipeline="rules")]
    filtered = m.filter_records(records, pipeline="full")
    assert len(filtered) == 1 and filtered[0]["pipeline"] == "full"


# ---------- 文件读写 ----------

def test_load_trace_skips_blank_lines_and_rejects_bad_json(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(
        json.dumps(_record(), ensure_ascii=False) + "\n\n" + "{not json}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="第 3 行"):
        m.load_trace([path])


def test_load_prices_rejects_bad_schema(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text('{"models": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        m.load_prices(path)


def test_default_price_file_is_valid():
    prices = m.load_prices()
    assert prices["currency"]
    assert isinstance(prices["models"], dict) and prices["models"]


def test_render_markdown_contains_metrics():
    summary = m.summarize(_records(), _prices())
    text = m.render_markdown(summary)

    assert "LLM 调用" in text
    assert "200.0" in text
    assert "P50" in text and "P95" in text
    assert "重试率" in text
    assert "unpriced" not in text.lower()


def test_main_writes_json_and_prints_markdown(tmp_path, capsys):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in _records()) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "metrics.json"
    prices_path = tmp_path / "prices.json"

    # 价格文件不存在时必须明确失败，而不是静默把成本算成 0
    with pytest.raises(SystemExit):
        m.main(["--trace", str(trace), "--prices", str(prices_path)])

    prices_path.write_text(json.dumps(_prices()), encoding="utf-8")
    code = m.main(["--trace", str(trace), "--prices", str(prices_path),
                   "--json-out", str(out_json)])
    assert code == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["llm"]["calls"] == 3
    assert "LLM 调用" in capsys.readouterr().out
