"""Agent 决策层测试：全部使用 fake LLM 与 monkeypatch 工具层，不触网、不调真模型。"""
from __future__ import annotations

import json

import pytest

import agent.graph as graph
from agent import prompts
from agent.graph import AgentDecisionError, decide_sector_news, run_agent


class FakeLLM:
    """按队列依次返回预设输出；队列耗尽后返回 final 空结果。"""

    def __init__(self, outputs: list[str | Exception]):
        self.outputs = list(outputs)
        self.calls: list[tuple[str, str]] = []
        self.temperatures: list[float | None] = []

    def complete(
        self, system_prompt: str, user_prompt: str, temperature: float | None = None
    ) -> str:
        self.calls.append((system_prompt, user_prompt))
        self.temperatures.append(temperature)
        if self.outputs:
            output = self.outputs.pop(0)
            if isinstance(output, Exception):
                raise output
            return output
        return json.dumps({"action": "final", "kept_ids": [], "reason": "队列耗尽"})


CANDIDATES = [
    {"id": "n0", "title": "某公司发布新一代AI芯片", "summary": "算力大幅提升"},
    {"id": "n1", "title": "今日天气晴朗", "summary": "与板块无关"},
]


# ---------- _parse_agent_action ----------

@pytest.mark.parametrize("text", [
    '{"action": "final", "kept_ids": ["n0"], "reason": "x"}',
    '```json\n{"action": "final", "kept_ids": ["n0"], "reason": "x"}\n```',
    '好的，结论如下：{"action": "final", "kept_ids": ["n0"], "reason": "x"} 以上。',
])
def test_parse_action_accepts_fenced_and_noisy(text):
    action = graph._parse_agent_action(text)
    assert action is not None and action["action"] == "final"


@pytest.mark.parametrize("text", ["", "没有JSON", "[]", '{"no_action": 1}'])
def test_parse_action_rejects_garbage(text):
    assert graph._parse_agent_action(text) is None


# ---------- decide_sector_news ----------

def test_decide_direct_final():
    llm = FakeLLM(['{"action": "final", "kept_ids": ["n0", "n999"], "reason": "保留芯片"}'])
    decision = decide_sector_news("半导体芯片", CANDIDATES, llm)
    assert decision.kept_ids == ["n0"]  # n999 不在候选中，被过滤
    assert "芯片" in decision.reason and decision.tool_calls == []


def test_decide_calls_whitelisted_tool_then_final(monkeypatch):
    calls = []
    monkeypatch.setattr(
        graph, "call_tool",
        lambda name, args: calls.append((name, args)) or {"matched": True, "reason": "ok"},
    )
    llm = FakeLLM([
        '{"action": "tool", "tool": "classify_news", "args": {"title": "今日天气晴朗", "sector": "半导体芯片"}}',
        '{"action": "final", "kept_ids": ["n0"], "reason": "n1复核不相关"}',
    ])
    decision = decide_sector_news("半导体芯片", CANDIDATES, llm)
    assert decision.kept_ids == ["n0"]
    assert calls and calls[0][0] == "classify_news"
    assert len(decision.tool_calls) == 1
    assert decision.tool_calls[0].ok and decision.tool_calls[0].latency_ms >= 0


def test_decide_rejects_non_whitelisted_tool(monkeypatch):
    monkeypatch.setattr(graph, "call_tool", lambda n, a: {})
    llm = FakeLLM([
        '{"action": "tool", "tool": "push_telegram", "args": {}}',
        '{"action": "final", "kept_ids": [], "reason": "放弃"}',
    ])
    decision = decide_sector_news("半导体芯片", CANDIDATES, llm)
    assert decision.kept_ids == [] and decision.tool_calls == []  # 白名单外工具不执行


def test_decide_budget_exhausted_raises(monkeypatch):
    monkeypatch.setattr(graph, "call_tool", lambda n, a: {"ok": True})
    # 每次都要求调工具，预算 2 次用完后仍不给 final -> 报错
    looping = ['{"action": "tool", "tool": "search_history", "args": {"query": "x"}}'] * 10
    llm = FakeLLM(looping)
    with pytest.raises(AgentDecisionError):
        decide_sector_news("半导体芯片", CANDIDATES, llm, max_tool_calls=2)


def test_decide_unparseable_retries_then_final():
    llm = FakeLLM([
        "让我想想……",
        '{"action": "final", "kept_ids": ["n1"], "reason": "都行"}',
    ])
    decision = decide_sector_news("半导体芯片", CANDIDATES, llm)
    assert decision.kept_ids == ["n1"]


def test_decide_empty_candidates_short_circuits():
    llm = FakeLLM([])
    decision = decide_sector_news("半导体芯片", [], llm)
    assert decision.kept_ids == [] and decision.tool_calls == [] and llm.calls == []


# ---------- run_agent 全流程（工具层全部 mock）----------

@pytest.fixture
def mock_tools(monkeypatch):
    state = {"cache_seen": False}

    def fake_call(name, args):
        if name == "fetch_sector_news":
            return {"sector": args["sector"], "count": 2, "warnings": [], "error": None,
                    "items": [
                        {"标题": "某公司发布新一代AI芯片", "新闻内容": "算力大幅提升",
                         "发布时间": "2026-11-16 09:00", "原文链接": "http://a/1"},
                        {"标题": "今日天气晴朗", "新闻内容": "无关",
                         "发布时间": "2026-11-16 09:10", "原文链接": "http://a/2"},
                    ]}
        if name == "filter_new_news":
            return {"total_in": 2, "kept": 2, "dropped": 0, "items": args["items"], "error": None}
        if name == "analyze_sentiment":
            return {"analysis": {"overall_sentiment": "positive", "importance": 3}, "error": None}
        if name == "rank_news":
            return {"count": len(args["items"]), "items": args["items"]}
        if name == "compose_digest":
            return {"sector": args["sector"], "digest": "日报内容", "used_count": len(args["items"]), "error": None}
        if name == "push_telegram":
            state["push"] = args
            return {"ok": True, "error": None}
        if name == "classify_news":
            return {"matched": "天气" not in args.get("title", ""), "reason": "规则", "error": None}
        raise AssertionError(f"unexpected tool {name}")

    monkeypatch.setattr(graph, "call_tool", fake_call)
    return state


def test_run_agent_happy_path(mock_tools):
    llm = FakeLLM([
        '{"focus": "新一代芯片", "tool_strategy": "按需查历史"}',
        '{"action": "final", "kept_ids": ["n0"], "reason": "保留芯片新闻"}',
        '{"remove_ids": [], "reason": "与板块相关"}',
    ])
    report = run_agent(["半导体芯片"], "2026-11-16", llm, push=True)
    s = report.sectors[0]
    assert s.fetched == 2 and s.after_dedupe == 2
    assert len(s.kept) == 1 and s.kept[0]["title"] == "某公司发布新一代AI芯片"
    assert not s.agent_fallback
    assert report.digests["半导体芯片"] == "日报内容"
    assert report.pushed
    assert mock_tools["push"]["feedback_items"] == [{
        "date": "2026-11-16", "sector": "半导体芯片",
        "title": "某公司发布新一代AI芯片", "link": "http://a/1",
    }]
    assert report.trace[0]["sector"] == "半导体芯片"
    assert report.trace[0]["plan"]["focus"] == "新一代芯片"
    assert "按需查历史" in llm.calls[1][1]
    assert report.summary()["llm_calls"] == 3 and report.summary()["tool_calls"] == 0


def test_decision_loop_runs_at_zero_temperature(mock_tools):
    """Planner / ReAct / Critic 三次调用都必须 temperature=0。

    决策链路上任何非零采样都会让同一批候选两次运行结果不同，
    对比实验和 bad case 回放随之失效。
    """
    llm = FakeLLM([
        '{"focus": "新一代芯片", "tool_strategy": "按需查历史"}',
        '{"action": "final", "kept_ids": ["n0"], "reason": "保留芯片新闻"}',
        '{"remove_ids": [], "reason": "与板块相关"}',
    ])
    run_agent(["半导体芯片"], "2026-11-16", llm)

    assert llm.temperatures == [0.0, 0.0, 0.0]


def test_decision_temperature_zero_survives_rule_fallback(mock_tools):
    """兜底路径下 Planner 仍应使用确定性采样，便于复现问题。"""
    llm = FakeLLM([
        '{"focus": "芯片", "tool_strategy": "按需复核"}',
        RuntimeError("网络故障"),
    ])
    run_agent(["半导体芯片"], "2026-11-16", llm)

    assert llm.temperatures == [0.0, 0.0]


def test_critic_uses_confirmed_same_sector_cases_and_removes_only_selected_ids(mock_tools, tmp_path):
    cases = tmp_path / "cases.jsonl"
    samples = [
        {"sector": "半导体芯片", "title": "历史广告", "type": "false_positive"},
        {"sector": "半导体芯片", "title": "未审核样例", "type": "pending"},
        {"sector": "人工智能", "title": "其他板块误判", "type": "false_positive"},
    ]
    cases.write_text("\n".join(
        json.dumps({"date": "2026-11-15", **row}, ensure_ascii=False) for row in samples
    ), encoding="utf-8")
    llm = FakeLLM([
        '{"focus": "芯片产业", "tool_strategy": "按需复核"}',
        '{"action": "final", "kept_ids": ["n0", "n1"]}',
        '{"remove_ids": ["n1", "n999", "n1"], "reason": "天气无关"}',
    ])
    report = run_agent(["半导体芯片"], "2026-11-16", llm, bad_cases_path=cases, compare=True)
    trace = report.trace[0]
    assert json.loads(llm.calls[2][1])["past_false_positives"] == ["历史广告"]
    assert trace["critic_removed"] == ["n1"]
    assert trace["critic_reason"] == "天气无关"
    assert report.sectors[0].dropped_ids == ["n1"]
    assert [item["id"] for item in trace["candidate_items"]] == ["n0", "n1"]
    assert trace["agent_selected"] == trace["rules_selected"] == trace["kept_items"]


@pytest.mark.parametrize("failure", ["乱输出", RuntimeError("网络故障"), "{}"])
def test_planner_and_critic_fail_open(mock_tools, failure, caplog):
    llm = FakeLLM([failure, '{"action": "final", "kept_ids": ["n0"]}', failure])
    report = run_agent(["半导体芯片"], "2026-11-16", llm)
    assert not report.sectors[0].agent_fallback
    assert report.trace[0]["plan"] is None
    assert report.trace[0]["critic_removed"] == []
    assert report.trace[0]["kept"] == 1
    assert "Planner 已跳过" in caplog.text and "Critic 已跳过" in caplog.text


def test_executor_request_error_falls_back(mock_tools):
    llm = FakeLLM(['{"focus": "芯片", "tool_strategy": "按需复核"}', TimeoutError()])
    report = run_agent(["半导体芯片"], "2026-11-16", llm, compare=True)
    assert report.trace[0]["agent_fallback"]
    assert report.trace[0]["llm_calls"] == 2
    assert len(report.sectors[0].kept) == 1


def test_run_agent_fallback_when_llm_none(mock_tools):
    report = run_agent(["半导体芯片"], "2026-11-16", llm=None)
    s = report.sectors[0]
    assert s.agent_fallback
    assert len(s.kept) == 1  # 规则兜底剔除了「天气」
    assert report.digests  # 兜底路径也照常出日报


def test_run_agent_fallback_when_decision_fails(mock_tools):
    llm = FakeLLM(["乱输出"] * 30)
    report = run_agent(["半导体芯片"], "2026-11-16", llm)
    s = report.sectors[0]
    assert s.agent_fallback and "规则兜底" in s.agent_reason


def test_run_agent_fetch_error_continues(monkeypatch):
    def fake_call(name, args):
        if name == "fetch_sector_news":
            return {"sector": args["sector"], "count": 0, "items": [], "warnings": [],
                    "error": "网络超时"}
        return {"items": [], "error": None}
    monkeypatch.setattr(graph, "call_tool", fake_call)
    report = run_agent(["半导体芯片"], "2026-11-16", FakeLLM([]))
    assert "网络超时" in (report.sectors[0].error or "")
    assert not report.digests


# ---------- 流水线消融 ----------

PLAN_OUT = '{"focus": "新一代芯片", "tool_strategy": "按需"}'
FINAL_OUT = '{"action": "final", "kept_ids": ["n0"], "reason": "保留"}'
CRITIC_OUT = '{"remove_ids": [], "reason": "相关"}'


@pytest.mark.parametrize("pipeline,outputs,expected_calls,expect_plan,expect_critic", [
    ("full", [PLAN_OUT, FINAL_OUT, CRITIC_OUT], 3, True, True),
    ("no-planner", [FINAL_OUT, CRITIC_OUT], 2, False, True),
    ("no-critic", [PLAN_OUT, FINAL_OUT], 2, True, False),
    ("react-only", [FINAL_OUT], 1, False, False),
])
def test_pipeline_ablation_controls_each_stage(
    mock_tools, pipeline, outputs, expected_calls, expect_plan, expect_critic
):
    """逐层关闭 Planner / Critic，用于测量各层贡献。

    队列必须与档位对齐：关掉 Planner 后它的输出不会被消费，
    留在队列里会被执行器当成无效动作而触发重试。
    """
    llm = FakeLLM(outputs)
    report = run_agent(["半导体芯片"], "2026-11-16", llm, pipeline=pipeline)

    assert len(llm.calls) == expected_calls
    assert (report.trace[0]["plan"] is not None) is expect_plan
    assert bool(report.trace[0]["critic_reason"]) is expect_critic
    assert report.trace[0]["pipeline"] == pipeline
    assert not report.sectors[0].agent_fallback


def test_pipeline_rules_bypasses_llm_entirely(mock_tools):
    """rules 档完全不调 LLM，作为纯基线。
    用会抛异常的 FakeLLM，确认一次调用都没发生。"""
    llm = FakeLLM([RuntimeError("不应被调用")] * 5)
    report = run_agent(["半导体芯片"], "2026-11-16", llm, pipeline="rules")

    assert llm.calls == []
    assert report.sectors[0].agent_fallback
    assert report.trace[0]["pipeline"] == "rules"
    assert not report.digests and not report.sectors[0].error
    assert len(report.sectors[0].kept) == 1


def test_pipeline_rejects_unknown_value(mock_tools):
    with pytest.raises(ValueError, match="未知的 pipeline"):
        run_agent(["半导体芯片"], "2026-11-16", FakeLLM([]), pipeline="half")


def test_pipeline_defaults_to_full(mock_tools):
    llm = FakeLLM([
        '{"focus": "芯片", "tool_strategy": "按需"}',
        '{"action": "final", "kept_ids": ["n0"]}',
        '{"remove_ids": [], "reason": "相关"}',
    ])
    report = run_agent(["半导体芯片"], "2026-11-16", llm)
    assert report.trace[0]["pipeline"] == "full"
    assert len(llm.calls) == 3


def test_no_critic_keeps_everything_executor_selected(mock_tools):
    """关掉 Critic 后，执行器保留的条目不再被削减。"""
    llm = FakeLLM([
        '{"focus": "芯片", "tool_strategy": "按需"}',
        '{"action": "final", "kept_ids": ["n0", "n1"]}',
        '{"remove_ids": ["n1"], "reason": "天气无关"}',
    ])
    with_critic = run_agent(["半导体芯片"], "2026-11-16", FakeLLM([
        '{"focus": "芯片", "tool_strategy": "按需"}',
        '{"action": "final", "kept_ids": ["n0", "n1"]}',
        '{"remove_ids": ["n1"], "reason": "天气无关"}',
    ]))
    without = run_agent(["半导体芯片"], "2026-11-16", llm, pipeline="no-critic")

    assert len(with_critic.sectors[0].kept) == 1
    assert len(without.sectors[0].kept) == 2


# ---------- 候选快照重放 ----------

def test_replay_uses_given_candidates_without_fetching(monkeypatch):
    """重放时不联网、不做增量过滤，保证评测与 gold 集严格同批。"""
    calls = []

    def fake_call(name, args):
        calls.append(name)
        if name == "analyze_sentiment":
            return {"analysis": {}, "error": None}
        if name == "rank_news":
            return {"count": len(args["items"]), "items": args["items"]}
        if name == "compose_digest":
            return {"error": "跳过"}
        if name == "classify_news":       # --compare 会用规则侧打分，属正常
            return {"matched": True, "reason": "规则", "error": None}
        raise AssertionError(f"重放时不应调用 {name}")

    monkeypatch.setattr(graph, "call_tool", fake_call)

    replay = {"半导体芯片": [
        {"标题": "某公司发布AI芯片", "新闻内容": "算力提升", "原文链接": "http://a/1"},
        {"标题": "今日天气晴朗", "新闻内容": "无关", "原文链接": "http://a/2"},
    ]}
    llm = FakeLLM(['{"action": "final", "kept_ids": ["n0"], "reason": "保留芯片"}'])
    report = run_agent(["半导体芯片"], "2026-11-16", llm, pipeline="react-only",
                       compare=True, candidates_by_sector=replay)

    assert "fetch_sector_news" not in calls
    assert "filter_new_news" not in calls
    assert report.sectors[0].fetched == 2
    assert report.sectors[0].after_dedupe == 2
    assert report.trace[0]["replay"] is True
    assert [i["title"] for i in report.trace[0]["candidate_items"]] == [
        "某公司发布AI芯片", "今日天气晴朗"
    ]


def test_replay_falls_back_to_fetch_for_sectors_not_provided(mock_tools):
    llm = FakeLLM(['{"action": "final", "kept_ids": ["n0"]}'])
    report = run_agent(["半导体芯片"], "2026-11-16", llm, pipeline="react-only",
                       candidates_by_sector={"黄金": [{"标题": "金价", "新闻内容": ""}]})
    assert report.sectors[0].fetched == 2   # 来自 mock_tools 的 fetch
    assert report.trace[0]["replay"] is False


# ---------- 过度过滤校准护栏 ----------
# 缺陷背景：gold 集上创新药板块 Agent 精确率 1.000、召回率 0.414（F1 0.585 vs
# 规则 0.879）。执行器把"不是核心进展""只是产业园配套"当成剔除理由——它做的是
# 重要性判定，而系统的定位是相关性过滤器。护栏把剔除理由收成闭集：表达不了
# "不够重要"，越权剔除就会被自动救回。

GUARD_CANDIDATES = [
    {"id": "n0", "title": "某药企III期临床达主要终点", "summary": "具体事件"},
    {"id": "n1", "title": "北上海生物医药产业园启动生态焕新行动", "summary": "板块产业动态"},
    {"id": "n2", "title": "金价回涨，逼近3700美元关口", "summary": "纯行情播报"},
]


def _final(kept: list[str], dropped=None, reason: str = "取舍") -> str:
    payload = {"action": "final", "kept_ids": kept, "reason": reason}
    if dropped is not None:
        payload["dropped"] = dropped
    return json.dumps(payload, ensure_ascii=False)


def test_drop_reasons_is_closed_set():
    assert set(graph.DROP_REASONS) == {
        "off_topic", "pure_quote", "advertisement", "tangential",
    }
    assert all(desc.strip() for desc in graph.DROP_REASONS.values())


def test_legal_drop_reason_is_honoured():
    llm = FakeLLM([_final(["n0", "n1"], [{"id": "n2", "why": "pure_quote"}])])
    decision = decide_sector_news("创新药", GUARD_CANDIDATES, llm)
    assert decision.kept_ids == ["n0", "n1"]
    assert decision.rescued == []
    assert decision.drop_manifest == {"n2": "pure_quote"}
    assert decision.guard_mode == "manifest"


def test_importance_based_drop_is_rescued():
    """闭集里没有"不够重要"，这正是本缺陷的原始形态。"""
    llm = FakeLLM([_final(["n0"], [
        {"id": "n1", "why": "not_important"},
        {"id": "n2", "why": "pure_quote"},
    ])])
    decision = decide_sector_news("创新药", GUARD_CANDIDATES, llm)
    assert decision.kept_ids == ["n0", "n1"]   # n1 救回，n2 的理由合法、仍然剔除
    assert decision.rescued == ["n1"]
    assert decision.drop_manifest == {"n2": "pure_quote"}
    assert "救回" in decision.reason and "n1" in decision.reason


def test_unlisted_drop_is_rescued():
    """清单漏写等于没给理由，按救回处理。"""
    llm = FakeLLM([_final(["n0"], [{"id": "n2", "why": "pure_quote"}])])
    decision = decide_sector_news("创新药", GUARD_CANDIDATES, llm)
    assert decision.kept_ids == ["n0", "n1"]
    assert decision.rescued == ["n1"]


def test_malformed_manifest_entry_is_rescued():
    llm = FakeLLM([_final(["n0"], ["n1", {"id": "n2", "why": "pure_quote"}])])
    decision = decide_sector_news("创新药", GUARD_CANDIDATES, llm)
    assert decision.kept_ids == ["n0", "n1"]
    assert decision.rescued == ["n1"]


def test_legacy_final_without_manifest_keeps_previous_behaviour():
    """没有 dropped 字段（旧协议或清单整体不可解析）时沿用旧语义，不擅自救回。

    否则一次 schema 失误就会把整批候选全放回来，精确率当场崩掉。
    """
    llm = FakeLLM([_final(["n0"])])
    decision = decide_sector_news("创新药", GUARD_CANDIDATES, llm)
    assert decision.kept_ids == ["n0"] and decision.rescued == []
    assert decision.guard_mode == "legacy" and decision.drop_manifest == {}


def test_unparseable_manifest_falls_back_to_legacy():
    llm = FakeLLM([_final(["n0"], "n1,n2")])
    decision = decide_sector_news("创新药", GUARD_CANDIDATES, llm)
    assert decision.kept_ids == ["n0"] and decision.guard_mode == "legacy"


def test_rescued_items_follow_candidate_order():
    """救回后按候选顺序输出，保证同一输入两次运行结果一致。

    模型给的顺序是 ["n2"]，救回 n1 后正确结果是 ["n1", "n2"] 而不是 ["n2", "n1"]。
    """
    llm = FakeLLM([_final(["n2"], [
        {"id": "n0", "why": "off_topic"},
        {"id": "n1", "why": "too_small"},
    ])])
    decision = decide_sector_news("创新药", GUARD_CANDIDATES, llm)
    assert decision.kept_ids == ["n1", "n2"]
    assert decision.rescued == ["n1"]


def test_executor_prompt_teaches_closed_set():
    prompt = prompts.executor_system_prompt("- classify_news: 复核归属", 12)
    for code in graph.DROP_REASONS:
        assert code in prompt
    assert "宁可剔除" not in prompt          # 旧的"拿不准就剔除"已在源头移除
    assert "相关性" in prompt                 # 判定口径明确为相关性而非重要性


def test_critic_prompt_forbids_importance_removal():
    assert "不够重要" in prompts.CRITIC_SYSTEM_PROMPT


def test_run_agent_trace_records_rescued_ids(mock_tools):
    llm = FakeLLM([
        _final(["n0"], [{"id": "n1", "why": "not_important"}]),
        '{"remove_ids": [], "reason": "相关"}',
    ])
    report = run_agent(["半导体芯片"], "2026-11-16", llm, pipeline="react-only")

    assert [i["title"] for i in report.sectors[0].kept] == [
        "某公司发布新一代AI芯片", "今日天气晴朗",
    ]
    assert report.trace[0]["rescued"] == ["n1"]
    assert report.sectors[0].rescued_ids == ["n1"]


def test_kept_wins_over_conflicting_drop_entry():
    """同一条既出现在 kept_ids 又出现在 dropped 里时以保留为准。"""
    llm = FakeLLM([_final(["n0"], [
        {"id": "n0", "why": "pure_quote"},
        {"id": "n1", "why": "off_topic"},
        {"id": "n2", "why": "pure_quote"},
    ])])
    decision = decide_sector_news("创新药", GUARD_CANDIDATES, llm)
    assert decision.kept_ids == ["n0"]
    assert decision.drop_manifest == {"n1": "off_topic", "n2": "pure_quote"}


def test_manifest_ids_outside_candidates_are_ignored():
    llm = FakeLLM([_final(["n0", "n1", "n2"], [{"id": "n404", "why": "off_topic"}])])
    decision = decide_sector_news("创新药", GUARD_CANDIDATES, llm)
    assert decision.kept_ids == ["n0", "n1", "n2"]
    assert decision.drop_manifest == {} and decision.rescued == []


@pytest.mark.parametrize("focus", [["临床进展", "产业政策"], "临床进展；产业政策"])
def test_planner_accepts_themes_and_sees_candidates_beyond_the_first_five(focus):
    candidates = [{"title": f"候选 {i}"} for i in range(7)]
    llm = FakeLLM([json.dumps({"focus": focus, "tool_strategy": "分类存疑时复核"})])
    plan = graph._plan_sector("创新药", candidates, llm)
    assert plan == {"focus": "临床进展；产业政策", "tool_strategy": "分类存疑时复核"}
    assert json.loads(llm.calls[0][1])["titles"][-1] == "候选 6"


@pytest.mark.parametrize("focus", [[], ["有效", 42], ["a", "b", "c", "d"]])
def test_planner_rejects_invalid_themes(focus):
    llm = FakeLLM([json.dumps({"focus": focus, "tool_strategy": "分类复核"})])
    assert graph._plan_sector("创新药", CANDIDATES, llm) is None


@pytest.mark.parametrize("decisions_only", [False, True])
def test_same_event_is_deduped_for_digest_not_classification(mock_tools, decisions_only):
    replay = {"创新药": [
        {"标题": "药企临床申请获受理", "原文链接": "https://a.test/a", "发布时间": "2026-11-16 09:00"},
        {"标题": "药企临床申请获受理", "原文链接": "https://a.test/b", "发布时间": "2026-11-16 10:00"},
    ]}
    llm = FakeLLM([_final(["n0"], [{"id": "n1", "why": "duplicate"}])])
    report = run_agent(["创新药"], "2026-11-16", llm, pipeline="react-only", compare=True,
                       candidates_by_sector=replay, decisions_only=decisions_only)
    trace = report.trace[0]
    assert [item["id"] for item in trace["agent_selected"]] == ["n0", "n1"]
    assert trace["rescued"] == ["n1"]
    assert trace["dedupe_removed"] == ([] if decisions_only else ["n0"])
    assert trace["truncated"] == 0
    assert trace["dispositions"][0]["stage"] == ("selected" if decisions_only else "duplicate")
    assert [item["id"] for item in trace["kept_items"]] == (["n0", "n1"] if decisions_only else ["n1"])
    assert bool(report.digests) != decisions_only


def test_blank_digest_is_not_pushed(mock_tools, monkeypatch):
    original = graph.call_tool
    monkeypatch.setattr(graph, "call_tool", lambda name, args:
                        {"digest": "  ", "error": None} if name == "compose_digest"
                        else original(name, args))
    llm = FakeLLM([_final(["n0"])])
    report = run_agent(["半导体芯片"], "2026-11-16", llm, pipeline="react-only", push=True)
    assert not report.digests and not report.pushed and "push" not in mock_tools


# ---------- Phase 0：LLM token / 耗时 / 重试账本 ----------

class MeteredLLM(FakeLLM):
    """在每次 complete 成功返回后向 recorder 追加一条调用记录，模拟真实 verifier。"""

    def __init__(self, outputs, *, retried_calls: frozenset[int] = frozenset()):
        super().__init__(outputs)
        from llm_provider import LLMCallRecorder

        self.recorder = LLMCallRecorder()
        self.model = "fake-model"
        self.retried_calls = retried_calls
        self._index = 0

    def complete(self, system_prompt, user_prompt, temperature=None):
        from llm_provider import LLMCallRecord

        retried = self._index in self.retried_calls
        self._index += 1
        try:
            output = super().complete(system_prompt, user_prompt, temperature)
        except Exception as exc:
            self.recorder.record(LLMCallRecord(
                model=self.model, prompt_version="v-test", operation="complete",
                latency_ms=7, prompt_tokens=0, completion_tokens=0,
                attempts=2 if retried else 1, retried=retried, ok=False,
                error=type(exc).__name__,
            ))
            raise
        self.recorder.record(LLMCallRecord(
            model=self.model, prompt_version="v-test", operation="complete",
            latency_ms=7, prompt_tokens=10, completion_tokens=2,
            attempts=2 if retried else 1, retried=retried, ok=True,
        ))
        return output


def test_trace_records_llm_tokens_latency_model_and_call_log(mock_tools):
    llm = MeteredLLM([
        '{"focus": "新一代芯片", "tool_strategy": "按需查历史"}',
        '{"action": "final", "kept_ids": ["n0"], "reason": "保留芯片新闻"}',
        '{"remove_ids": [], "reason": "与板块相关"}',
    ])
    report = run_agent(["半导体芯片"], "2026-11-16", llm)

    result = report.sectors[0]
    trace = report.trace[0]
    assert result.llm_calls == 3
    assert result.llm_latency_ms >= 0
    assert result.prompt_tokens == 30
    assert result.completion_tokens == 6
    assert result.llm_retries == 0
    assert trace["llm_calls"] == 3
    assert trace["llm_latency_ms"] >= 0
    assert trace["prompt_tokens"] == 30
    assert trace["completion_tokens"] == 6
    assert trace["llm_retries"] == 0
    assert trace["llm_model"] == "fake-model"
    assert trace["e2e_latency_ms"] >= 0
    assert [r["prompt_tokens"] for r in trace["llm_call_log"]] == [10, 10, 10]
    assert all(r["ok"] for r in trace["llm_call_log"])


def test_compact_profile_and_digest_usage_trace_separates_stages(monkeypatch, mock_tools):
    llm = MeteredLLM([
        '{"focus":["芯片"],"tool_strategy":"按需检索"}',
        '{"action":"final","kept_ids":["n0"]}',
        '{"remove_ids":[],"reason":"相关"}',
        '日报内容',
    ])
    original = graph.call_tool

    def call(name, args):
        if name == 'compose_digest':
            return {'digest': llm.complete('日报提示', '日报内容')}
        return original(name, args)

    monkeypatch.setattr(graph, 'call_tool', call)
    trace = run_agent(['半导体芯片'], '2026-11-16', llm, compact=True).trace[0]
    assert trace['prompt_profile'] == 'compact'
    assert len(trace['llm_call_log']) == 3
    assert trace['digest_llm_call_log'][0]['model'] == 'fake-model'
    assert trace['digest_llm_call_log'][0]['prompt_tokens'] == 10
    assert trace['e2e_latency_ms'] >= trace['decision_e2e_latency_ms']
    assert llm.calls[0][0] == prompts.COMPACT_PLANNER_SYSTEM_PROMPT
    assert llm.calls[1][0].startswith(prompts.COMPACT_EXECUTOR_SYSTEM_PROMPT.split('@@')[0])
    assert llm.calls[2][0] == prompts.COMPACT_CRITIC_SYSTEM_PROMPT
    assert llm.temperatures == [0.0, 0.0, 0.0, None]


def test_trace_counts_retried_llm_calls_and_survives_fallback(mock_tools):
    llm = MeteredLLM(
        ['{"focus": "芯片", "tool_strategy": "按需复核"}', TimeoutError("网络故障")],
        retried_calls=frozenset({0}),
    )
    report = run_agent(["半导体芯片"], "2026-11-16", llm)

    trace = report.trace[0]
    assert trace["agent_fallback"] is True
    assert trace["llm_calls"] == 2
    # 失败调用也留痕，但 token 记 0；只有 Planner 那一次成功调用贡献 token
    assert trace["prompt_tokens"] == 10
    assert trace["completion_tokens"] == 2
    assert trace["llm_retries"] == 1
    assert [r["retried"] for r in trace["llm_call_log"]] == [True, False]
    assert [r["ok"] for r in trace["llm_call_log"]] == [True, False]


def test_trace_for_rules_pipeline_has_zero_llm_metrics(mock_tools):
    report = run_agent(["半导体芯片"], "2026-11-16", llm=None, pipeline="rules")

    trace = report.trace[0]
    assert trace["llm_calls"] == 0
    assert trace["prompt_tokens"] == 0
    assert trace["completion_tokens"] == 0
    assert trace["llm_latency_ms"] == 0
    assert trace["llm_retries"] == 0
    assert trace["llm_call_log"] == []
    assert trace["llm_model"] is None
    assert trace["e2e_latency_ms"] >= 0


def test_decision_llm_accumulates_tokens_and_retries_from_recorder():
    from llm_provider import LLMCallRecorder

    recorder = LLMCallRecorder()
    llm = MeteredLLM(
        ['{"action": "final", "kept_ids": ["n0"]}'], retried_calls=frozenset({0})
    )
    llm.recorder = recorder
    decision_llm = graph.DecisionLLM(llm, recorder=recorder)

    decision_llm.complete("系统", "用户")

    assert decision_llm.calls == 1
    assert decision_llm.prompt_tokens == 10
    assert decision_llm.completion_tokens == 2
    assert decision_llm.retries == 1
    assert len(decision_llm.calls_log) == 1


# ---------- Phase 3：search_news 与日报引用 ----------

def test_decide_search_news_results_are_collected(monkeypatch):
    def fake_call(name, args):
        assert name == "search_news"
        return {"query": "芯片", "count": 1, "error": None, "items": [{
            "title": "某公司发布新一代AI芯片", "snippet": "算力大幅提升",
            "link": "http://a/1", "news_key": "http://a/1",
            "publish_time": "2026-11-16 09:00", "sector": "半导体芯片",
        }]}

    monkeypatch.setattr(graph, "call_tool", fake_call)
    llm = FakeLLM([
        '{"action": "tool", "tool": "search_news", "args": {"query": "芯片"}}',
        '{"action": "final", "kept_ids": ["n0"], "reason": "正文证实属于板块"}',
    ])
    decision = decide_sector_news("半导体芯片", CANDIDATES, llm)

    assert decision.kept_ids == ["n0"]
    assert len(decision.tool_calls) == 1 and decision.tool_calls[0].tool == "search_news"
    assert len(decision.retrieved) == 1 and decision.retrieved[0]["n"] == 1
    assert decision.retrieved[0]["title"] == "某公司发布新一代AI芯片"


def test_run_agent_writes_retrieval_and_citations_to_trace_and_push(monkeypatch):
    from tools import search_news as search_news_tool

    class FakeRetriever:
        def search(self, query, **kwargs):
            return [{
                "title": "某公司发布新一代AI芯片", "snippet": "算力大幅提升",
                "link": "http://a/1", "news_key": "http://a/1",
                "publish_time": "2026-11-16 09:00", "sector": "半导体芯片",
                "source": "来源", "score": 0.02,
            }]

    search_news_tool.set_retriever(FakeRetriever())
    state = {}

    def fake_call(name, args):
        if name == "fetch_sector_news":
            return {"sector": args["sector"], "count": 1, "warnings": [], "error": None, "items": [
                {"标题": "某公司发布新一代AI芯片", "新闻内容": "算力大幅提升",
                 "发布时间": "2026-11-16 09:00", "原文链接": "http://a/1"},
            ]}
        if name == "filter_new_news":
            return {"items": args["items"], "error": None}
        if name == "analyze_sentiment":
            return {"analysis": {}, "error": None}
        if name == "rank_news":
            return {"items": args["items"]}
        if name == "compose_digest":
            state["digest_args"] = args
            return {"sector": args["sector"], "digest": "板块偏利好[1]。", "used_count": 1,
                    "citations": [{"index": 1, "title": "某公司发布新一代AI芯片",
                                   "link": "http://a/1", "news_key": "http://a/1",
                                   "publish_time": "2026-11-16 09:00", "sector": "半导体芯片"}],
                    "error": None}
        if name == "push_telegram":
            state["push"] = args
            return {"ok": True, "error": None}
        raise AssertionError(f"unexpected tool {name}")

    monkeypatch.setattr(graph, "call_tool", fake_call)
    llm = FakeLLM([
        '{"focus": "AI芯片", "tool_strategy": "按需检索"}',
        '{"action": "final", "kept_ids": ["n0"], "reason": "保留"}',
        '{"remove_ids": [], "reason": "相关"}',
    ])
    try:
        report = run_agent(["半导体芯片"], "2026-11-16", llm, push=True)
    finally:
        search_news_tool.set_retriever(None)

    trace = report.trace[0]
    assert len(trace["retrieval"]) == 1 and trace["retrieval"][0]["n"] == 1
    assert trace["citations"][0]["index"] == 1
    # decisions-only 重放没有日报；离线 CI 至少让含引用的 trace 真正经过门禁。
    from agent.eval import evaluate_citations, gate_citation_metrics
    checks = gate_citation_metrics(evaluate_citations(report.trace), min_precision=0.9)
    assert checks[0]['status'] == 'pass'
    assert state["digest_args"]["snippets"][0]["link"] == "http://a/1"
    assert report.citations["半导体芯片"][0]["link"] == "http://a/1"
    assert "来源" in state["push"]["content"] and "http://a/1" in state["push"]["content"]


def test_executor_rag_trace_and_prompt_delta(monkeypatch):
    from agent.metrics import summarize
    from rag.embed import FakeEmbedder
    from rag.retrieve import HybridRetriever
    from rag.store import RagStore
    from tools import search_news

    llm = MeteredLLM([
        '{"action":"tool","tool":"search_news","args":{"query":"芯片"}}',
        '{"action":"final","kept_ids":["n0"]}',
    ])
    monkeypatch.setenv('RAG_COMPACT_CONTEXT', '1')
    with RagStore(':memory:') as store:
        emb = FakeEmbedder()
        store.index_items([{'title': '芯片上市', 'link': 'https://a/1', 'content': '进展'}], emb)
        monkeypatch.setattr(search_news, '_retriever', HybridRetriever(store, emb))
        report = run_agent(['芯片'], '2026-12-15', llm, pipeline='react-only', decisions_only=True,
                           candidates_by_sector={'芯片': [{'标题': '芯片'}]})
    trace = report.trace[0]
    assert trace['rag_events'][0]['source'] == 'executor'
    assert trace['retrieval'][0]['link'] == 'https://a/1'
    assert '芯片上市' in llm.calls[1][1] and 'https://a/1' not in llm.calls[1][1]
    delta = summarize(report.trace, {})['rag']['search_prompt_delta']
    assert delta['samples'] == 1 and delta['avg'] == 0


# ---------- Phase 4：no-rag 消融 ----------

def test_no_rag_pipeline_removes_search_news_from_tools_and_retrieval(monkeypatch):
    class FakeRetriever:
        def search(self, query, **kwargs):
            return [{"title": "证据", "snippet": "片段", "link": "http://a/1",
                     "news_key": "http://a/1", "publish_time": "", "sector": "半导体芯片"}]

    from tools import search_news as search_news_tool

    search_news_tool.set_retriever(FakeRetriever())
    digest_args = {}

    def fake_call(name, args):
        if name == "fetch_sector_news":
            return {"sector": args["sector"], "count": 1, "warnings": [], "error": None, "items": [
                {"标题": "某公司发布新一代AI芯片", "新闻内容": "算力提升",
                 "发布时间": "2026-11-16 09:00", "原文链接": "http://a/1"},
            ]}
        if name in ("filter_new_news", "rank_news"):
            return {"items": args["items"], "error": None}
        if name == "analyze_sentiment":
            return {"analysis": {}, "error": None}
        if name == "compose_digest":
            digest_args.update(args)
            return {"sector": args["sector"], "digest": "日报", "error": None, "citations": []}
        if name == "search_news":
            raise AssertionError("no-rag 档位不应调用 search_news")
        raise AssertionError(f"unexpected tool {name}")

    monkeypatch.setattr(graph, "call_tool", fake_call)
    llm = FakeLLM([
        '{"focus": "芯片", "tool_strategy": "按需"}',
        '{"action": "final", "kept_ids": ["n0"], "reason": "保留"}',
        '{"remove_ids": [], "reason": "相关"}',
    ])
    try:
        report = run_agent(["半导体芯片"], "2026-11-16", llm, pipeline="no-rag")
    finally:
        search_news_tool.set_retriever(None)

    assert len(llm.calls) == 3  # no-rag 仍保留 Planner / Executor / Critic
    assert "- search_news:" not in llm.calls[1][0]  # 工具文档里没有 search_news
    assert "classify_news" in llm.calls[1][0]
    assert digest_args["snippets"] == []
    assert report.trace[0]["retrieval"] == [] and report.trace[0]["citations"] == []


def test_no_rag_rejects_search_news_action(monkeypatch):
    monkeypatch.setattr(graph, "call_tool", lambda n, a: {})
    llm = FakeLLM([
        '{"action": "tool", "tool": "search_news", "args": {"query": "芯片"}}',
        '{"action": "final", "kept_ids": ["n0"], "reason": "保留"}',
    ])
    decision = decide_sector_news(
        "半导体芯片", CANDIDATES, llm, allowed_tools=graph.EXECUTOR_ALLOWED_TOOLS_NO_RAG
    )
    assert decision.tool_calls == [] and decision.kept_ids == ["n0"]


def test_planner_array_and_classification_before_truncation(mock_tools):
    candidates = [{"标题": f"芯片{i}"} for i in range(12)]
    llm = FakeLLM([
        '{"focus": ["芯片", "算力"], "tool_strategy": "复核"}',
        '{"action": "final", "kept_ids": ["n0","n1","n2","n3","n4","n5","n6","n7","n8","n9","n10"], "reason":"相关"}',
        '{"remove_ids": [], "reason": "通过"}',
    ])
    report = run_agent(["半导体芯片"], "2026-11-16", llm, push=True,
                       candidates_by_sector={"半导体芯片": candidates})
    record = report.trace[0]
    assert record["plan"]["focus"] == "芯片；算力"
    assert record["classified"] == 11 and record["truncated"] == 1
    assert record["kept"] == 10 and record["delivery"] == "sent"
    assert len(record["dispositions"]) == 12
    assert record["dispositions"][-1]["stage"] == "agent_rejected"


def test_blank_digest_is_never_pushed(mock_tools, monkeypatch):
    dispatch = graph.call_tool

    def blank(name, args):
        if name == "compose_digest":
            return {"digest": "  ", "error": None}
        return dispatch(name, args)

    monkeypatch.setattr(graph, "call_tool", blank)
    report = run_agent(["人工智能"], "2026-11-16", None, push=True)
    assert not report.digests and not report.pushed and "push" not in mock_tools
    assert not report.trace[0]["digest_ready"]
