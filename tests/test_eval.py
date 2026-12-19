"""agent/eval.py 测试：分层抽样、双侧指标、McNemar 配对检验。"""
from __future__ import annotations

import json

import pytest

from agent import eval as ev


def _item(title: str, link: str = "", item_id: str = "") -> dict[str, str]:
    return {"id": item_id, "title": title, "link": link}


def _record(date: str, sector: str, candidates, agent, rules, **extra) -> dict:
    return {
        "date": date, "sector": sector,
        "candidate_items": candidates,
        "agent_selected": agent,
        "rules_selected": rules,
        "llm_calls": 3,
        **extra,
    }


# ---------- cell_of ----------

@pytest.mark.parametrize("in_agent,in_rules,expected", [
    (True, True, "both"),
    (True, False, "agent_only"),
    (False, True, "rules_only"),
    (False, False, "neither"),
])
def test_cell_of_covers_all_four_cells(in_agent, in_rules, expected):
    item = _item("某芯片新闻", "http://a/1")
    agent = {"http://a/1"} if in_agent else set()
    rules = {"http://a/1"} if in_rules else set()
    assert ev.cell_of(item, agent, rules) == expected


# ---------- sample_gold ----------

def _trace(**kwargs) -> dict:
    a, b, c, d = (_item(t, f"http://a/{i}") for i, t in enumerate(["A", "B", "C", "D"]))
    record = _record(
        "2026-12-01", "半导体芯片", [a, b, c, d],
        agent=[a, b], rules=[a, c], **kwargs,
    )
    return {("2026-12-01", "半导体芯片"): record}


def test_sample_gold_includes_consistent_items_as_negatives():
    """两侧都没选的条目必须入样，否则没有真负例，精确率算不出来。"""
    rows = ev.sample_gold(_trace(), rates={"both": 1.0, "neither": 1.0})
    cells = {}
    for row in rows:
        cells[row["title"]] = (row["agent_kept"], row["rules_kept"])

    assert cells == {
        "A": (True, True),      # both
        "B": (True, False),     # agent_only
        "C": (False, True),     # rules_only
        "D": (False, False),    # neither —— 关键：真负例
    }


def test_sample_gold_skips_fallback_and_missing_llm_records():
    assert ev.sample_gold(_trace(agent_fallback=True)) == []
    assert ev.sample_gold(_trace(llm_calls=0)) == []


def test_sample_gold_skips_records_without_candidates():
    trace = {("2026-12-01", "半导体芯片"): _record("2026-12-01", "半导体芯片", [], [], [])}
    assert ev.sample_gold(trace) == []


def test_sample_gold_rate_zero_excludes_bucket():
    rows = ev.sample_gold(_trace(), rates={"both": 0.0, "neither": 0.0,
                                           "agent_only": 1.0, "rules_only": 1.0})
    assert {row["title"] for row in rows} == {"B", "C"}


def test_sample_gold_is_deterministic_for_same_seed():
    a, b, c, d, e = (_item(t, f"http://a/{i}") for i, t in enumerate("ABCDE"))
    trace = {("2026-12-01", "S"): _record("2026-12-01", "S", [a, b, c, d, e], [a], [a])}
    first = [r["title"] for r in ev.sample_gold(trace, rates={"neither": 0.4}, seed=7)]
    second = [r["title"] for r in ev.sample_gold(trace, rates={"neither": 0.4}, seed=7)]
    assert first == second


def test_sample_gold_leaves_gold_blank_for_labeling():
    rows = ev.sample_gold(_trace())
    assert all(row["gold"] == "" for row in rows)
    assert all("note" in row for row in rows)


def test_sample_gold_dedupes_by_date_sector_and_key():
    a = _item("重复标题", "http://a/1")
    trace = {
        ("2026-12-01", "S"): _record("2026-12-01", "S", [a, a], [a], [a]),
    }
    rows = ev.sample_gold(trace)
    assert len(rows) == 1


# ---------- load_gold ----------

def test_load_gold_missing_file_is_empty(tmp_path):
    assert ev.load_gold(tmp_path / "nope.jsonl") == []


def test_load_gold_rejects_bad_json(tmp_path):
    path = tmp_path / "gold.jsonl"
    path.write_text("{不是 json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="不是合法 JSON"):
        ev.load_gold(path)


def test_load_gold_rejects_unknown_label(tmp_path):
    path = tmp_path / "gold.jsonl"
    path.write_text(json.dumps({"title": "x", "gold": "maybe"}, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="gold 取值非法"):
        ev.load_gold(path)


def test_load_gold_rejects_row_without_key(tmp_path):
    path = tmp_path / "gold.jsonl"
    path.write_text(json.dumps({"gold": "keep"}, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="缺少标题/链接"):
        ev.load_gold(path)


def test_merge_labels_fills_by_link_then_title():
    rows = [{"title": "甲", "link": "http://x"}, {"title": "乙", "link": ""}]
    ev.merge_labels(rows, {"http://x": "keep", "乙": "drop"})
    assert [r["gold"] for r in rows] == ["keep", "drop"]


# ---------- 指标 ----------

def test_metrics_on_known_matrix():
    m = ev.metrics({"tp": 8, "fp": 2, "fn": 4, "tn": 6})
    assert m["precision"] == pytest.approx(8 / 10)
    assert m["recall"] == pytest.approx(8 / 12)
    assert m["f1"] == pytest.approx(2 * 0.8 * (8 / 12) / (0.8 + 8 / 12))
    assert m["support"] == 20
    assert m["positives"] == 12
    assert m["accuracy"] == pytest.approx(14 / 20)


def test_metrics_with_empty_matrix_returns_zero_not_crash():
    m = ev.metrics({"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0


def test_metrics_precision_zero_when_no_positive_prediction():
    m = ev.metrics({"tp": 0, "fp": 0, "fn": 5, "tn": 5})
    assert m["precision"] == 0.0 and m["recall"] == 0.0


def test_confusion_ignores_unlabeled_and_unsure_rows():
    rows = [
        {"gold": "keep", "agent_kept": True},
        {"gold": "", "agent_kept": True},
        {"gold": "unsure", "agent_kept": True},
        {"gold": "drop", "agent_kept": False},
    ]
    assert ev.confusion(rows, "agent") == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}


def test_confusion_uses_rules_side_field():
    rows = [{"gold": "keep", "agent_kept": True, "rules_kept": False}]
    assert ev.confusion(rows, "rules") == {"tp": 0, "fp": 0, "fn": 1, "tn": 0}


# ---------- McNemar ----------

def test_mcnemar_no_disagreement_is_not_significant():
    result = ev.mcnemar(0, 0)
    assert result["p_value"] == 1.0 and result["significant"] is False


def test_mcnemar_symmetric_disagreement_is_not_significant():
    result = ev.mcnemar(5, 5)
    assert result["method"] == "exact"
    assert result["p_value"] == pytest.approx(1.0)


def test_mcnemar_exact_small_sample():
    """b=10, c=0：双侧精确二项 p = 2 * (1/2^10)。"""
    result = ev.mcnemar(10, 0)
    assert result["method"] == "exact"
    assert result["p_value"] == pytest.approx(2 / 1024)
    assert result["significant"] is True


def test_mcnemar_uses_chi2_for_large_sample():
    result = ev.mcnemar(30, 5)
    assert result["method"] == "chi2-corrected"
    assert result["n"] == 35
    assert result["p_value"] < 0.001
    assert result["significant"] is True


def test_mcnemar_large_sample_without_difference():
    result = ev.mcnemar(20, 20)
    assert result["method"] == "chi2-corrected"
    assert result["p_value"] > 0.05
    assert result["significant"] is False


# ---------- evaluate 端到端 ----------

def _gold(rows: list[tuple[str, str, bool, bool, str]]) -> list[dict]:
    return [
        {"date": "2026-12-01", "sector": sector, "title": title, "link": "",
         "agent_kept": agent, "rules_kept": rules, "gold": gold}
        for sector, title, agent, rules, gold in rows
    ]


def test_evaluate_end_to_end():
    rows = _gold([
        ("半导体芯片", "a", True, True, "keep"),     # 两侧都对
        ("半导体芯片", "b", True, False, "keep"),    # 仅 Agent 对
        ("半导体芯片", "c", True, False, "keep"),    # 仅 Agent 对
        ("半导体芯片", "d", True, False, "drop"),    # 仅 Agent 错（规则对）
        ("半导体芯片", "e", False, False, "drop"),   # 两侧都对
    ])
    result = ev.evaluate(rows)

    agent = result["sides"]["agent"]
    rules = result["sides"]["rules"]
    assert (agent["tp"], agent["fp"], agent["fn"], agent["tn"]) == (3, 1, 0, 1)
    assert (rules["tp"], rules["fp"], rules["fn"], rules["tn"]) == (1, 0, 2, 2)
    assert agent["f1"] > rules["f1"]
    assert result["delta"]["f1"] == pytest.approx(agent["f1"] - rules["f1"])
    # 仅 Agent 判对 2 条，仅规则判对 1 条
    assert result["mcnemar"]["b"] == 2 and result["mcnemar"]["c"] == 1


def test_evaluate_counts_unlabeled_and_unsure():
    rows = _gold([("S", "a", True, True, "keep")])
    rows += [
        {"sector": "S", "title": "b", "link": "", "agent_kept": True,
         "rules_kept": True, "gold": ""},
        {"sector": "S", "title": "c", "link": "", "agent_kept": True,
         "rules_kept": True, "gold": "unsure"},
    ]
    result = ev.evaluate(rows)
    assert result["samples"]["labeled"] == 1
    assert result["samples"]["unlabeled"] == 1
    assert result["samples"]["unsure"] == 1


def test_evaluate_by_sector_splits_correctly():
    rows = _gold([
        ("半导体芯片", "a", True, False, "keep"),
        ("人工智能", "b", True, False, "drop"),
    ])
    result = ev.evaluate(rows)
    assert set(result["by_sector"]) == {"半导体芯片", "人工智能"}
    assert result["by_sector"]["半导体芯片"]["agent"]["f1"] == 1.0
    assert result["by_sector"]["人工智能"]["agent"]["f1"] == 0.0


def test_evaluate_on_empty_gold_does_not_crash():
    result = ev.evaluate([])
    assert result["samples"]["labeled"] == 0
    assert result["sides"]["agent"]["f1"] == 0.0
    assert "没有已标注样本" in ev.render_markdown(result)


# ---------- 报告 ----------

def test_render_markdown_contains_both_sides_and_delta():
    rows = _gold([
        ("半导体芯片", "a", True, False, "keep"),
        ("半导体芯片", "b", False, True, "drop"),
    ])
    text = ev.render_markdown(ev.evaluate(rows))
    assert "Agent" in text and "规则基线" in text
    assert "McNemar" in text
    assert "Δ（Agent − 规则）" in text


# ---------- 某一侧未运行时的处理 ----------

def test_confusion_skips_none_predictions():
    """None 表示该侧没跑过，不能被当成 False（全部剔除）。"""
    rows = [
        {"gold": "keep", "agent_kept": None},
        {"gold": "drop", "agent_kept": None},
    ]
    assert ev.confusion(rows, "agent") == {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def test_evaluate_marks_side_unavailable_rather_than_zero_f1():
    rows = _gold([("S", "a", None, True, "keep")])
    result = ev.evaluate(rows)
    assert result["sides"]["agent"]["available"] is False
    assert result["sides"]["rules"]["available"] is True
    assert result["sides"]["rules"]["f1"] == 1.0


def test_mcnemar_only_uses_rows_where_both_sides_ran():
    rows = _gold([
        ("S", "a", None, False, "keep"),   # Agent 未跑，不能计入配对
        ("S", "b", True, False, "keep"),
    ])
    result = ev.evaluate(rows)
    assert result["samples"]["paired"] == 1
    assert result["mcnemar"]["b"] == 1 and result["mcnemar"]["c"] == 0


def test_render_markdown_shows_unavailable_side_instead_of_numbers():
    rows = _gold([("S", "a", None, True, "keep")])
    text = ev.render_markdown(ev.evaluate(rows))
    assert "未运行" in text
    assert "—" in text


# ---------- 消融分组 ----------

def test_sample_gold_keeps_same_item_across_pipelines():
    """同一候选在不同档位的 trace 里都要入样，不能被去重挤掉。"""
    a = _item("同一条新闻", "http://a/1")
    trace = {}
    for pipeline in ("full", "no-critic"):
        record = _record("2026-12-01", "S", [a], [a], [a])
        record["pipeline"] = pipeline
        trace[("2026-12-01", f"S-{pipeline}")] = {**record, "sector": f"S-{pipeline}"}
    rows = ev.sample_gold(trace, rates={"both": 1.0})
    assert {r["pipeline"] for r in rows} == {"full", "no-critic"}
    assert len(rows) == 2


def test_sample_gold_defaults_pipeline_to_full_when_absent():
    rows = ev.sample_gold(_trace())
    assert rows[0]["pipeline"] == "full"


def test_evaluate_filters_by_pipeline():
    rows = [
        {"sector": "S", "title": "a", "link": "", "pipeline": "full",
         "agent_kept": True, "rules_kept": False, "gold": "keep"},
        {"sector": "S", "title": "b", "link": "", "pipeline": "no-critic",
         "agent_kept": False, "rules_kept": False, "gold": "keep"},
    ]
    assert ev.evaluate(rows, pipeline="full")["sides"]["agent"]["recall"] == 1.0
    assert ev.evaluate(rows, pipeline="no-critic")["sides"]["agent"]["recall"] == 0.0


def test_compare_pipelines_returns_one_entry_per_present_pipeline():
    rows = [
        {"sector": "S", "title": "a", "link": "", "pipeline": "full",
         "agent_kept": True, "rules_kept": True, "gold": "keep"},
        {"sector": "S", "title": "b", "link": "", "pipeline": "no-critic",
         "agent_kept": True, "rules_kept": True, "gold": "keep"},
    ]
    comparisons = ev.compare_pipelines(rows)
    assert set(comparisons) == {"full", "no-critic"}
    assert comparisons["full"]["sides"]["agent"]["f1"] == 1.0


def test_render_ablation_shows_delta_against_full():
    rows = [
        {"sector": "S", "title": "a", "link": "", "pipeline": "full",
         "agent_kept": True, "rules_kept": True, "gold": "keep"},
        {"sector": "S", "title": "b", "link": "", "pipeline": "no-critic",
         "agent_kept": False, "rules_kept": False, "gold": "keep"},
    ]
    text = ev.render_ablation(ev.compare_pipelines(rows))
    assert "消融对比" in text
    assert "| full |" in text and "| no-critic |" in text
    assert "-1.000" in text


def test_render_ablation_handles_empty_input():
    assert "无可对比" in ev.render_ablation({})


def test_nonzero_rate_keeps_at_least_one_from_small_bucket():
    """round(1 * 0.3) == 0 会让小桶一条都抽不到，负例随之消失。"""
    rows = ev.sample_gold(_trace(), rates={"both": 0.1, "neither": 0.1,
                                           "agent_only": 0.1, "rules_only": 0.1})
    assert {row["title"] for row in rows} == {"A", "B", "C", "D"}


def test_rate_zero_still_excludes_bucket():
    rows = ev.sample_gold(_trace(), rates={"both": 0.0, "neither": 0.0,
                                           "agent_only": 1.0, "rules_only": 1.0})
    assert {row["title"] for row in rows} == {"B", "C"}


# ---------- CI 门禁 ----------

def test_gate_passes_when_metrics_above_floor():
    rows = _gold([("S", "a", True, True, "keep"), ("S", "b", False, False, "drop")])
    report = ev.gate(rows, rules_min_f1=0.9, min_samples=2)
    assert report["ok"] is True
    assert {c["status"] for c in report["checks"]} == {"pass"}


def test_gate_fails_when_f1_below_floor():
    rows = _gold([("S", "a", True, False, "drop")])  # 规则全保留，精确率 0
    report = ev.gate(rows, rules_min_f1=0.8)
    assert report["ok"] is False
    assert any(c["status"] == "fail" for c in report["checks"])


def test_gate_fails_when_sample_count_too_small():
    """防止把 gold 集删到十几条来刷高分。"""
    rows = _gold([("S", "a", True, True, "keep")])
    report = ev.gate(rows, rules_min_f1=0.5, min_samples=200)
    assert report["ok"] is False
    assert [c["status"] for c in report["checks"] if c["check"] == "min_samples"] == ["fail"]


def test_gate_skips_side_that_has_not_run():
    rows = _gold([("S", "a", None, True, "keep")])
    report = ev.gate(rows, agent_min_f1=0.99)
    check = [c for c in report["checks"] if c["check"] == "agent_f1"][0]
    assert check["status"] == "skipped"
    assert report["ok"] is True


def test_gate_ignores_unset_thresholds():
    rows = _gold([("S", "a", True, True, "keep")])
    report = ev.gate(rows)
    assert report["checks"] == []
    assert report["ok"] is True


def test_gate_cli_exit_code(monkeypatch, tmp_path, capsys):
    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps({"sector": "S", "title": "a", "link": "", "rules_kept": True,
                    "agent_kept": True, "gold": "keep"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["eval", "gate", "--gold", str(good),
                                     "--min-rules-f1", "0.9", "--min-samples", "1"])
    assert ev.main() == 0

    # 规则把真负例也保留了，F1 掉到 0，必须让流水线变红
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"sector": "S", "title": "b", "link": "", "rules_kept": True,
                    "agent_kept": True, "gold": "drop"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["eval", "gate", "--gold", str(bad),
                                     "--min-rules-f1", "0.9"])
    assert ev.main() == 1


def test_render_gate_marks_failure():
    rows = _gold([("S", "a", True, False, "drop")])
    text = ev.render_gate(ev.gate(rows, rules_min_f1=0.8))
    assert "未通过" in text and "失败" in text


# ---------- 候选快照读取 ----------

def test_load_candidates_groups_by_sector_and_restores_cn_keys(tmp_path):
    path = tmp_path / "cand.jsonl"
    rows = [
        {"sector": "半导体芯片", "title": "甲", "content": "乙",
         "link": "http://a/1", "publish_time": "2026-12-15 09:00",
         "source": "东财", "gold": "keep"},
        {"sector": "黄金", "title": "丙", "content": "",
         "link": "http://a/2", "gold": "drop"},
    ]
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    grouped = ev.load_candidates(path)

    assert set(grouped) == {"半导体芯片", "黄金"}
    item = grouped["半导体芯片"][0]
    # Agent 侧仍按中文键读取，回放时必须还原
    assert item["标题"] == "甲" and item["新闻内容"] == "乙"
    assert item["原文链接"] == "http://a/1" and item["发布时间"] == "2026-12-15 09:00"


def test_load_candidates_missing_file_returns_empty(tmp_path):
    assert ev.load_candidates(tmp_path / "nope.jsonl") == {}


def test_load_candidates_rejects_row_without_sector(tmp_path):
    path = tmp_path / "cand.jsonl"
    path.write_text(json.dumps({"title": "无板块"}, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="缺少 sector"):
        ev.load_candidates(path)


# ---------- 预测回填 ----------

def _trace_record(sector, candidates, selected, pipeline="full", date="2026-12-01"):
    return {"date": date, "sector": sector, "pipeline": pipeline,
            "candidate_items": [{"link": l} for l in candidates],
            "agent_selected": [{"link": l} for l in selected]}


def test_apply_trace_fills_predictions_from_selected_links():
    rows = [
        {"date": "2026-12-15", "sector": "S", "title": "a", "link": "http://a/1",
         "agent_kept": None, "rules_kept": True, "gold": "keep"},
        {"date": "2026-12-15", "sector": "S", "title": "b", "link": "http://a/2",
         "agent_kept": None, "rules_kept": True, "gold": "drop"},
    ]
    trace = {("2026-12-01", "S"): _trace_record("S", ["http://a/1", "http://a/2"], ["http://a/1"])}

    result = ev.apply_trace(rows, trace)

    assert result["filled"] == 2 and result["missing"] == 0
    assert [r["agent_kept"] for r in result["rows"]] == [True, False]
    assert {r["pipeline"] for r in result["rows"]} == {"full"}


def test_apply_trace_ignores_date_difference():
    """trace 的日期是运行日期，gold 的是采集日期，重放历史快照时必然不同。"""
    rows = [{"date": "2026-12-15", "sector": "S", "title": "a", "link": "http://a/1",
             "agent_kept": None, "rules_kept": True, "gold": "keep"}]
    trace = {("2026-12-16", "S"): _trace_record("S", ["http://a/1"], ["http://a/1"])}
    assert ev.apply_trace(rows, trace)["filled"] == 1


def test_apply_trace_leaves_unseen_rows_untouched():
    """没跑过的行必须保持 None，不能被当成“全部剔除”。"""
    rows = [{"date": "2026-12-15", "sector": "未覆盖", "title": "a",
             "link": "http://a/9", "agent_kept": None, "rules_kept": True, "gold": "keep"}]
    result = ev.apply_trace(rows, {("2026-12-01", "S"): _trace_record("S", ["http://a/9"], [])})

    assert result["missing"] == 1
    assert result["rows"][0]["agent_kept"] is None
    assert ev.evaluate(result["rows"])["sides"]["agent"]["available"] is False


def test_apply_trace_ignores_other_pipelines():
    rows = [{"date": "2026-12-15", "sector": "S", "title": "a",
             "link": "http://a/1", "agent_kept": None, "rules_kept": True, "gold": "keep"}]
    trace = {("2026-12-01", "S"): _trace_record("S", ["http://a/1"], ["http://a/1"],
                                                pipeline="no-critic")}

    assert ev.apply_trace(rows, trace)["missing"] == 1
    assert ev.apply_trace(rows, trace, pipeline="no-critic")["filled"] == 1


def test_apply_trace_does_not_mutate_input():
    rows = [{"date": "2026-12-15", "sector": "S", "title": "a",
             "link": "http://a/1", "agent_kept": None, "rules_kept": True, "gold": "keep"}]
    trace = {("2026-12-01", "S"): _trace_record("S", ["http://a/1"], ["http://a/1"])}
    ev.apply_trace(rows, trace)
    assert rows[0]["agent_kept"] is None


def test_prediction_index_excludes_items_absent_from_candidates():
    """不在候选里的链接不应进索引，否则会被当成 False。"""
    trace = {("2026-12-01", "S"): _trace_record("S", ["http://a/1"], ["http://a/1"])}
    index = ev.prediction_index(trace)
    assert index == {("S", "http://a/1"): True}


def test_run_writes_ablation_when_multiple_pipelines_present(monkeypatch, tmp_path):
    rows = []
    for pipeline, kept in (("full", True), ("rules", False)):
        rows.append({"date": "2026-12-15", "sector": "S", "title": "a", "link": "http://a/1",
                     "rules_kept": False, "agent_kept": kept, "gold": "keep",
                     "pipeline": pipeline})
    gold = tmp_path / "gold.jsonl"
    gold.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")
    out = tmp_path / "report.md"
    monkeypatch.setattr("sys.argv", ["eval", "run", "--gold", str(gold), "--out", str(out)])

    assert ev.main() == 0
    text = out.read_text(encoding="utf-8")
    assert "消融对比" in text
    assert "| full |" in text and "| rules |" in text


@pytest.mark.parametrize("invalid", ["fallback", "no_calls", "missing", "no_rules", "wrong_pipeline", "not_replay"])
def test_replay_gate_rejects_invalid_runs_even_with_frozen_predictions(invalid):
    url = "http://a/1"
    gold = [{"sector": "S", "link": url, "gold": "keep", "agent_kept": True, "rules_kept": True}]
    record = {**_trace_record("S", [url], [url]), "replay": True, "llm_calls": 1}
    overrides = {"fallback": {"agent_fallback": True}, "no_calls": {"llm_calls": 0},
                 "missing": {"candidate_items": []}, "no_rules": {"rules_selected": None},
                 "wrong_pipeline": {"pipeline": "rules"}, "not_replay": {"replay": False}}
    with pytest.raises(ValueError, match="重放覆盖不足"):
        ev.gate_replay_rows(gold, {("2026-12-01", "S"): record | overrides[invalid]},
                            pipeline="full", require_agent=True)


def test_replay_gate_scores_fresh_predictions_not_frozen_ones():
    url = "http://a/1"
    gold = [{"sector": "S", "link": url, "gold": "keep", "agent_kept": True, "rules_kept": True}]
    record = {**_trace_record("S", [url], []), "replay": True, "llm_calls": 1,
              "rules_selected": []}
    rows = ev.gate_replay_rows(gold, {("2026-12-01", "S"): record}, pipeline="full", require_agent=True)
    assert not ev.gate(rows, agent_min_f1=0.78)["ok"]
    assert not rows[0]["rules_kept"] and gold[0]["agent_kept"]


# ---------- Phase 4：检索与引用评测 ----------

class _FakeRetriever:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return self.mapping.get(query, [])


def test_evaluate_retrieval_metrics_and_filters():
    rows = [
        {"id": "r1", "query": "q1", "sector": "半导体芯片", "expected_news_keys": ["k1"]},
        {"id": "r2", "query": "q2", "sector": "创新药", "expected_news_keys": ["k2", "k3"]},
        {"id": "r3", "query": "q3", "sector": "黄金", "expected_news_keys": ["k9"]},
        {"id": "r4", "query": "", "sector": "黄金", "expected_news_keys": ["k9"]},
        {"id": "r5", "query": "q5", "sector": "黄金", "expected_news_keys": []},
    ]
    retriever = _FakeRetriever({
        "q1": [{"news_key": "k2"}, {"news_key": "k1"}],
        "q2": [{"news_key": "k2"}],
        "q3": [{"news_key": "kx"}],
    })

    result = ev.evaluate_retrieval(rows, retriever, k=5)

    assert result["samples"] == 3 and result["skipped"] == 2
    assert result["aggregate"]["recall_at_k"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert result["aggregate"]["mrr"] == pytest.approx((1 / 2 + 1.0 + 0.0) / 3)
    assert result["aggregate"]["hit_rate"] == pytest.approx(2 / 3)
    assert result["by_sector"]["创新药"]["recall_at_k"] == pytest.approx(0.5)
    # sector 与 limit 被透传给检索器
    assert retriever.calls[0] == {"query": "q1", "sector": "半导体芯片", "limit": 5}


def test_render_retrieval_and_empty_result():
    result = ev.evaluate_retrieval([], _FakeRetriever({}))
    assert result["samples"] == 0 and result["aggregate"]["recall_at_k"] is None
    text = ev.render_retrieval(result)
    assert "Recall@5" in text and "—" in text


def test_evaluate_citations_checks_markers_against_retrieval():
    snippets = [
        {"title": "A", "link": "http://a", "news_key": "http://a"},
        {"title": "B", "link": "http://b", "news_key": "http://b"},
    ]
    trace = {
        ("2026-12-15", "半导体芯片"): {
            "digest": "结论[1]，另一个[2]，乱标[9]。",
            "retrieval": snippets,
            "citations": [
                {"index": 1, "link": "http://a", "news_key": "http://a"},
                {"index": 2, "link": "http://wrong", "news_key": "http://b"},
            ],
        },
        ("2026-12-15", "黄金"): {"digest": "", "retrieval": [], "citations": []},
    }
    result = ev.evaluate_citations(trace)
    assert result["sectors"] == 1
    assert result["markers"] == 3 and result["valid_markers"] == 2
    assert result["citation_precision"] == pytest.approx(2 / 3)
    assert result["citations"] == 2 and result["grounded_citations"] == 1
    assert "引用正确率" in ev.render_citations(result)


def test_gate_retrieval_and_citation_metrics():
    report = ev.evaluate_retrieval(
        [{"query": "q", "sector": "", "expected_news_keys": ["k"]}],
        _FakeRetriever({"q": [{"news_key": "k"}]}),
    )
    checks = ev.gate_retrieval_metrics(report, min_recall=0.7, min_samples=50)
    statuses = {c["check"]: c["status"] for c in checks}
    assert statuses == {"retrieval_samples": "fail", "retrieval_recall@5": "pass"}

    empty = ev.evaluate_retrieval([], _FakeRetriever({}))
    assert ev.gate_retrieval_metrics(empty, min_recall=0.7)[0]["status"] == "fail"


def _cited_trace():
    return {
        "date": "2026-12-15", "sector": "S", "pipeline": "full", "digest": "结论[1]。再引用[1]。",
        "retrieval": [{"n": 1, "snippet": "支持材料", "link": "https://example.invalid/1", "news_key": "k1"}],
        "citations": [{"index": 1, "link": "https://example.invalid/1", "news_key": "k1"}],
    }


@pytest.mark.parametrize("mutation", ["none", "missing_table", "bad_index", "blank_link", "wrong_link",
                                      "wrong_key", "bool_index", "duplicate", "orphan", "uncited_sector"])
def test_citation_gate_fails_closed_on_missing_or_inconsistent_evidence(mutation):
    record = _cited_trace()
    records = [record]
    if mutation == "none":
        records = [{"digest": "", "retrieval": [], "citations": []}]
    elif mutation == "missing_table":
        record["citations"] = []
    elif mutation == "bad_index":
        record["digest"] += "无对应来源[9]。"
    elif mutation == "blank_link":
        record["retrieval"][0]["link"] = record["citations"][0]["link"] = " "
    elif mutation == "wrong_link":
        record["citations"][0]["link"] += "/wrong"
    elif mutation == "wrong_key":
        record["citations"][0]["news_key"] = "wrong"
    elif mutation == "bool_index":
        record["citations"][0]["index"] = True
    elif mutation == "duplicate":
        record["citations"].append(record["citations"][0].copy())
    elif mutation == "orphan":
        record["retrieval"].append({**record["retrieval"][0], "n": 2})
        record["citations"].append({**record["citations"][0], "index": 2})
    else:
        records.append({"digest": "另一板块未引用。"})
    checks = ev.gate_citation_metrics(ev.evaluate_citations(records), min_precision=1.0)
    assert "fail" in {check["status"] for check in checks}


def test_citation_gate_accepts_repeated_marker_with_one_source_entry():
    result = ev.evaluate_citations([_cited_trace()])
    assert result["markers"] == result["valid_markers"] == 2
    assert result["citations"] == result["grounded_citations"] == 1
    assert {check["status"] for check in ev.gate_citation_metrics(result, min_precision=1.0)} == {"pass"}


def test_citation_gate_cli_cannot_pass_a_decisions_only_trace(monkeypatch, tmp_path):
    url = "https://example.invalid/1"
    trace = _trace_record("S", [url], [url]) | {"replay": True, "rules_selected": [{"link": url}]}
    trace_path = ev.save_gold([trace], tmp_path / "decisions.jsonl")
    gold_path = ev.save_gold([{"sector": "S", "link": url, "gold": "keep"}], tmp_path / "gold.jsonl")
    monkeypatch.setattr("sys.argv", ["eval", "gate", "--gold", str(gold_path), "--trace", str(trace_path),
                                     "--min-citation-precision", "0.9"])
    assert ev.main() == 1


def test_offline_citation_smoke_cli_generates_fresh_citations_and_audit(monkeypatch, tmp_path):
    from urllib.request import OpenerDirector

    def no_network(*args, **kwargs):
        pytest.fail("离线引用门禁尝试访问网络")

    monkeypatch.setattr(OpenerDirector, "open", no_network)
    monkeypatch.setattr("socket.getaddrinfo", no_network)
    monkeypatch.setenv("RAG_EMBEDDER", "bge-m3")
    monkeypatch.setenv("RAG_RERANKER", "bge")
    trace_path = tmp_path / "smoke.jsonl"
    monkeypatch.setattr("sys.argv", ["eval", "citation-smoke", "--trace-out", str(trace_path)])
    assert ev.main() == 0
    result = ev.evaluate_citations(ev.load_trace([trace_path]))
    assert result["sectors"] == 2
    assert result["markers"] == result["grounded_citations"] == 4

    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr("sys.argv", ["eval", "citation-audit", "--trace", str(trace_path), "--out", str(audit_path),
                                     "--limit", "1", "--seed", "123"])
    assert ev.main() == 0
    row, = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert row["digest"][row["marker_offset"]:].startswith(f"[{row['index']}]")
    assert row["retrieved_snippet"]["link"] == row["citation_entries"][0]["link"]
    assert row["retrieved_snippet"]["snippet"] and row["human_verdict"] == row["human_note"] == ""
    first = audit_path.read_text(encoding="utf-8")
    assert ev.main() == 0
    assert audit_path.read_text(encoding="utf-8") == first


def test_offline_citation_smoke_cli_fails_if_production_extractor_loses_citations(monkeypatch):
    import digest

    monkeypatch.setattr(digest, "extract_citations", lambda *_: [])
    monkeypatch.setattr("sys.argv", ["eval", "citation-smoke"])
    assert ev.main() == 1


def test_offline_citation_smoke_cli_fails_if_corpus_missing(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["eval", "citation-smoke", "--candidates", str(tmp_path / "missing.jsonl")])
    with pytest.raises(SystemExit) as exc:
        ev.main()
    assert exc.value.code == 1


def test_retrieval_eval_dataset_shape_and_keys_exist():
    rows = ev.load_retrieval_eval()
    assert 50 <= len(rows) <= 100
    from rag.chunk import normalize_news_key

    known_keys = set()
    with open(ev.DEFAULT_RETRIEVAL_CANDIDATES, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                known_keys.add(normalize_news_key(row.get("link"), row.get("title")))
    for row in rows:
        assert row["query"] and row["sector"]
        assert row["expected_news_keys"]
        assert set(row["expected_news_keys"]) <= known_keys


def test_natural_retrieval_eval_labels_match_snapshot_and_are_not_title_copies():
    from rag.chunk import normalize_news_key

    rows = ev.load_retrieval_eval(ev.DATA_DIR / "retrieval_eval_natural.jsonl")
    snapshot = {row["id"]: row for row in ev.load_retrieval_eval(ev.DEFAULT_RETRIEVAL_CANDIDATES)}
    assert len(rows) >= 11 and len({row["id"] for row in rows}) == len(rows)
    for row in rows:
        sources = [snapshot[source] for source in row["source_ids"]]
        assert sources and row["query"].strip() and row["note"].strip()
        assert set(row["expected_news_keys"]) == {
            normalize_news_key(source["link"], source["title"]) for source in sources
        }
        assert all(source["sector"] == row["sector"] and source["title"] != row["query"]
                   for source in sources)


def test_retrieval_eval_with_fake_embedder_meets_gate():
    rows = ev.load_retrieval_eval()
    retriever = ev.build_retrieval_retriever(embedder_name="fake")
    result = ev.evaluate_retrieval(rows, retriever)
    assert result["aggregate"]["recall_at_k"] >= 0.7


@pytest.mark.parametrize("extra, expected", [
    ({}, 1), ({"decisions_only": True}, 0), ({"pipeline": "rules"}, 0), ({"kept": 0}, 0),
])
def test_partial_digest_coverage(extra, expected):
    record = {"pipeline": "full", "kept": 2, "digest": " ", **extra}
    result = ev.evaluate_citations([_cited_trace(), record])
    checks = ev.gate_citation_metrics(result, min_precision=1.0)
    assert any(c["status"] == "fail" for c in checks) == bool(expected)
    assert result["missing_digests"] == expected
