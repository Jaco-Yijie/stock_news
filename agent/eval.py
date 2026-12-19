"""离线评测：分层 gold 集、双侧 Precision/Recall/F1 与 McNemar 配对检验。

与 agent/bad_case.py 的分工：
- bad_case 只采集"两侧分歧"的条目做主动学习，样本有偏，不能直接算准确率；
- 本模块额外抽样"两侧一致"的条目，使 gold 集同时含有正例与负例，
  精确率和召回率的分母才成立。

约定：以 keep 为正类。两侧评的是同一批候选，属配对二元分类，
因此显著性用 McNemar 检验而非独立样本 t 检验。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from agent.bad_case import item_key
from paths import DATA_DIR

GOLD_KEEP = "keep"
GOLD_DROP = "drop"
# unsure 表示"标不出来"，评测时整条排除，不计入任何一侧的分子分母。
GOLD_UNSURE = "unsure"
GOLD_LABELS = {GOLD_KEEP, GOLD_DROP, GOLD_UNSURE}

GOLD_PATH = DATA_DIR / "gold_set.jsonl"

# 分层抽样比例。分歧条目信息量最高，全标；一致条目抽样以补足分母。
DEFAULT_SAMPLE_RATES = {"agent_only": 1.0, "rules_only": 1.0, "both": 0.3, "neither": 0.3}

SIDES = ("agent", "rules")
CELLS = ("both", "agent_only", "rules_only", "neither")


# ---------- trace 读取 ----------

def load_trace(paths: Iterable[str | Path]) -> dict[tuple[str, str], dict[str, Any]]:
    """读取一个或多个 trace 文件，按 (date, sector) 索引；后写的覆盖先写的。"""
    trace: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if not record.get("date") or not record.get("sector"):
                    continue
                trace[(record["date"], record["sector"])] = record
    return trace


def _keys(items: Iterable[dict[str, Any]]) -> set[str]:
    return {key for key in map(item_key, items) if key}


def cell_of(item: dict[str, Any], agent_keys: set[str], rules_keys: set[str]) -> str:
    """把候选分成 4 格：两侧都选 / 仅 Agent / 仅规则 / 两侧都没选。"""
    key = item_key(item)
    in_agent = key in agent_keys
    in_rules = key in rules_keys
    if in_agent and in_rules:
        return "both"
    if in_agent:
        return "agent_only"
    if in_rules:
        return "rules_only"
    return "neither"


# ---------- gold 集抽样 ----------

def sample_gold(
    trace: dict[tuple[str, str], dict[str, Any]],
    *,
    rates: dict[str, float] | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """按板块分层抽样，产出待标注的 gold 条目（gold 字段留空，等人工填写）。

    同一 (date, sector, key) 只保留一条；两侧都未选的条目同样入样，
    它们提供真负例，缺了就算不出精确率。
    """
    rates = {**DEFAULT_SAMPLE_RATES, **(rates or {})}
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()

    for (date, sector), record in sorted(trace.items()):
        candidates = record.get("candidate_items") or []
        if not candidates or record.get("agent_fallback") or not record.get("llm_calls"):
            # 兜底或未真正走 Agent 的记录没有对比价值，不进入 gold 集。
            continue
        pipeline = record.get("pipeline") or "full"
        agent_keys = _keys(record.get("agent_selected") or [])
        rules_keys = _keys(record.get("rules_selected") or [])

        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in candidates:
            if not item_key(item):
                continue
            buckets[cell_of(item, agent_keys, rules_keys)].append(item)

        for cell in CELLS:
            bucket = buckets.get(cell) or []
            rate = max(0.0, min(1.0, rates.get(cell, 0.0)))
            if not bucket or rate <= 0:
                take = 0
            elif rate >= 1.0:
                take = len(bucket)
            else:
                # round(1 * 0.3) == 0 会把小桶整桶抹掉，导致某些板块
                # 一个负例都没有、精确率算不出来。非零比例至少取一条。
                take = max(1, int(round(len(bucket) * rate)))
            for item in rng.sample(bucket, min(take, len(bucket))):
                key = item_key(item)
                # 消融时同一候选会出现在多个档位的 trace 里，
                # 必须把 pipeline 并入去重键，否则后一次会把前一次挤掉。
                marker = (pipeline, date, sector, key)
                if marker in seen:
                    continue
                seen.add(marker)
                rows.append({
                    "date": date,
                    "sector": sector,
                    "pipeline": pipeline,
                    "title": item.get("title", ""),
                    "link": item.get("link", ""),
                    "agent_kept": cell in ("both", "agent_only"),
                    "rules_kept": cell in ("both", "rules_only"),
                    "gold": "",
                    "note": "",
                })
    return rows


def save_gold(rows: list[dict[str, Any]], path: str | Path = GOLD_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_gold(path: str | Path = GOLD_PATH) -> list[dict[str, Any]]:
    """读取 gold 集；格式错误直接报错，静默跳过会让指标悄悄失真。"""
    path = Path(path)
    try:
        handle = path.open(encoding="utf-8")
    except FileNotFoundError:
        return []
    rows: list[dict[str, Any]] = []
    with handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {number} 行不是合法 JSON") from exc
            if not isinstance(row, dict) or not item_key(row):
                raise ValueError(f"{path} 第 {number} 行缺少标题/链接")
            if row.get("gold") not in GOLD_LABELS | {""}:
                raise ValueError(f"{path} 第 {number} 行 gold 取值非法：{row.get('gold')!r}")
            rows.append(row)
    return rows


def load_candidates(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """读取候选快照，按板块分组，供 Agent 在同一批候选上重放。

    快照的意义在于可复现：重新抓取会得到另一批新闻，指标就没法和
    已标注的 gold 集对齐。这里把落盘的英文字段还原成抓取链路的
    中文键，下游无需改动。
    """
    path = Path(path)
    try:
        handle = path.open(encoding="utf-8")
    except FileNotFoundError:
        return {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {number} 行不是合法 JSON") from exc
            if not isinstance(row, dict) or not row.get("sector"):
                raise ValueError(f"{path} 第 {number} 行缺少 sector")
            grouped[row["sector"]].append({
                "标题": row.get("title", ""),
                "新闻内容": row.get("content", ""),
                "发布时间": row.get("publish_time", ""),
                "原文链接": row.get("link", ""),
                "来源媒体": row.get("source", ""),
            })
    return dict(grouped)


def merge_labels(
    rows: list[dict[str, Any]], labels: dict[str, str]
) -> list[dict[str, Any]]:
    """按 link 或 title 回填标签；labels 的键与 item_key 一致。"""
    for row in rows:
        key = item_key(row)
        if key in labels:
            row["gold"] = labels[key]
    return rows


# ---------- 指标 ----------

def confusion(gold_rows: list[dict[str, Any]], side: str) -> dict[str, int]:
    """按一侧的预测算混淆矩阵；以 keep 为正类。

    预测值为 None 表示该侧尚未运行，整行跳过——把它当成 False 会把
    "没跑过" 算成 "全部剔除"，指标会被伪造出来。
    """
    field = f"{side}_kept"
    matrix = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for row in gold_rows:
        gold = row.get("gold")
        if gold not in (GOLD_KEEP, GOLD_DROP):
            continue
        predicted = row.get(field)
        if predicted is None:
            continue
        if gold == GOLD_KEEP:
            matrix["tp" if predicted else "fn"] += 1
        else:
            matrix["fp" if predicted else "tn"] += 1
    return matrix


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def metrics(matrix: dict[str, int]) -> dict[str, float | int]:
    tp, fp, fn, tn = matrix["tp"], matrix["fp"], matrix["fn"], matrix["tn"]
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "support": tp + fp + fn + tn,
        "positives": tp + fn,
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "accuracy": _ratio(tp + tn, tp + fp + fn + tn),
    }


def mcnemar(agent_correct: int, rules_correct: int, *, alpha: float = 0.05) -> dict[str, Any]:
    """McNemar 配对检验：同批样本、两侧结果是否显著不同。

    b = 仅 Agent 判对，c = 仅规则判对。小样本用精确二项检验，
    样本量足够时用带连续性校正的卡方（仅 1 个自由度，p 可直接由 erfc 求得）。
    """
    b, c = agent_correct, rules_correct
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n": 0, "p_value": 1.0, "method": "无分歧", "significant": False}
    if n <= 25:
        tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
        p_value = min(1.0, 2 * tail)
        method = "exact"
    else:
        chi2 = (abs(b - c) - 1) ** 2 / n
        p_value = math.erfc(math.sqrt(chi2 / 2))
        method = "chi2-corrected"
    return {
        "b": b, "c": c, "n": n,
        "p_value": p_value,
        "method": method,
        "significant": p_value < alpha,
    }


def evaluate(
    gold_rows: list[dict[str, Any]], *, pipeline: str | None = None
) -> dict[str, Any]:
    """双侧指标、差值、配对检验，以及按板块的拆解。

    pipeline 给定时只统计该消融档位的行——同一批候选在不同档位下的
    预测互斥，混在一起算会把重复样本当成独立样本。
    """
    if pipeline is not None:
        gold_rows = [r for r in gold_rows if (r.get("pipeline") or "full") == pipeline]
    labeled = [row for row in gold_rows if row.get("gold") in (GOLD_KEEP, GOLD_DROP)]
    sides = {side: metrics(confusion(labeled, side)) for side in SIDES}
    for side in SIDES:
        sides[side]["available"] = sides[side]["support"] > 0

    # McNemar 只在两侧都跑过的行上做配对，否则配对不成立。
    paired = [
        row for row in labeled
        if row.get("agent_kept") is not None and row.get("rules_kept") is not None
    ]
    agent_only = sum(
        1 for row in paired
        if bool(row["agent_kept"]) == (row["gold"] == GOLD_KEEP)
        and bool(row["rules_kept"]) != (row["gold"] == GOLD_KEEP)
    )
    rules_only = sum(
        1 for row in paired
        if bool(row["rules_kept"]) == (row["gold"] == GOLD_KEEP)
        and bool(row["agent_kept"]) != (row["gold"] == GOLD_KEEP)
    )

    result = {
        "samples": {
            "total_rows": len(gold_rows),
            "labeled": len(labeled),
            "unlabeled": sum(1 for r in gold_rows if not r.get("gold")),
            "unsure": sum(1 for r in gold_rows if r.get("gold") == GOLD_UNSURE),
            "keep": sum(1 for r in labeled if r["gold"] == GOLD_KEEP),
            "drop": sum(1 for r in labeled if r["gold"] == GOLD_DROP),
            "paired": len(paired),
        },
        "sides": sides,
        "delta": {
            key: sides["agent"][key] - sides["rules"][key]
            for key in ("precision", "recall", "f1")
        },
        "mcnemar": mcnemar(agent_correct=agent_only, rules_correct=rules_only),
    }
    result["by_sector"] = _by_sector(labeled)
    return result


def compare_pipelines(gold_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """按消融档位分别评测，观察 Planner / Critic 各自的边际贡献。"""
    from agent.graph import PIPELINES  # 延迟导入，避免评测模块拖入工具链依赖

    present = {row.get("pipeline") or "full" for row in gold_rows}
    return {
        pipeline: evaluate(gold_rows, pipeline=pipeline)
        for pipeline in PIPELINES
        if pipeline in present
    }


def render_ablation(comparisons: dict[str, dict[str, Any]]) -> str:
    """消融表：每档相对完整链路的 F1 变化。"""
    if not comparisons:
        return "无可对比的消融档位。\n"
    lines = ["## 消融对比", "", "| 档位 | Precision | Recall | F1 | ΔF1（相对 full） | 样本 |",
             "|---|---:|---:|---:|---:|---:|"]
    base = comparisons.get("full", {}).get("sides", {}).get("agent", {}).get("f1")
    for pipeline, result in comparisons.items():
        m = result["sides"]["agent"]
        if not m.get("available", True):
            lines.append(f"| {pipeline} | — | — | — | — | 未运行 |")
            continue
        delta = f"{m['f1'] - base:+.3f}" if base is not None and pipeline != "full" else "—"
        lines.append(
            f"| {pipeline} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} "
            f"| {delta} | {m['support']} |"
        )
    lines.append("")
    return "\n".join(lines)


def prediction_index(
    trace: dict[tuple[str, str], dict[str, Any]], *, pipeline: str | None = None
) -> dict[tuple[str, str], bool]:
    """把 trace 展开成 (板块, 候选键) → 是否保留 的索引。

    不按 (date, sector) 索引：trace 里的 date 是**运行日期**，gold 集里的
    date 是**新闻采集日期**。重放历史快照时二者必然不同（今天重放昨天抓的
    候选），用日期做键会把全部样本判为缺失，指标直接空掉。

    「没被选中」和「不在候选里」必须区分开：前者是 False，后者根本不该出现在
    索引中——混为一谈会让没跑过的样本被当成“全部剔除”，凭空造出 F1 = 0。
    因此这里遍历 candidate_items 建立全集，而不是只遍历 agent_selected。
    """
    index: dict[tuple[str, str], bool] = {}
    for record in trace.values():
        record_pipeline = record.get("pipeline") or "full"
        if pipeline is not None and record_pipeline != pipeline:
            continue
        sector = record.get("sector") or ""
        selected = _keys(record.get("agent_selected") or [])
        for item in record.get("candidate_items") or []:
            key = item_key(item)
            if key:
                index[(sector, key)] = key in selected
    return index


def apply_trace(
    gold_rows: list[dict[str, Any]],
    trace: dict[tuple[str, str], dict[str, Any]],
    *,
    pipeline: str = "full",
) -> dict[str, Any]:
    """把某一档位的 Agent 预测回填到 gold 行。

    只覆盖 trace 里确实出现过的候选；其余保持原值，因为预测为 None 表示
    「该侧没跑过」，把它当 False 会凭空造出 F1 = 0。

    返回填了几行、缺几行，缺的行如实报出来而不是静默跳过——gold 集与 trace
    对不上时，指标会少算样本却看不出来。
    """
    index = prediction_index(trace, pipeline=pipeline)
    filled = missing = 0
    rows: list[dict[str, Any]] = []
    for row in gold_rows:
        updated = dict(row)
        key = (row.get("sector") or "", item_key(row))
        if key not in index:
            missing += 1
            rows.append(updated)
            continue
        updated["agent_kept"] = index[key]
        updated["pipeline"] = pipeline
        filled += 1
        rows.append(updated)
    return {"rows": rows, "filled": filled, "missing": missing}


def gate_replay_rows(
    gold_rows: list[dict[str, Any]],
    trace: dict[tuple[str, str], dict[str, Any]],
    *,
    pipeline: str,
    require_agent: bool,
) -> list[dict[str, Any]]:
    """仅用本次重放的预测；兜底、缺失快照和不完整覆盖不能通过门禁。"""
    indexes: dict[str, dict[tuple[str, str], bool]] = {"rules": {}, "agent": {}}
    for record in trace.values():
        if (record.get("pipeline") != pipeline or not record.get("replay")
                or record.get("snapshot_error")):
            continue
        candidates = record.get("candidate_items")
        if not isinstance(candidates, list):
            continue
        sector = record["sector"]
        for side in indexes:
            if side == "agent" and (record.get("agent_fallback") or not record.get("llm_calls")):
                continue
            selected = record.get(f"{side}_selected")
            if isinstance(selected, list):
                kept = _keys(selected)
                indexes[side].update({(sector, key): key in kept for key in _keys(candidates)})
    rows = []
    missing = Counter()
    for row in gold_rows:
        if row.get("gold") not in (GOLD_KEEP, GOLD_DROP):
            continue
        key = (row.get("sector") or "", item_key(row))
        fresh = dict(row, pipeline=pipeline)
        for side, index in indexes.items():
            fresh[f"{side}_kept"] = index.get(key)
            if key not in index and (side == "rules" or require_agent):
                missing[side] += 1
        rows.append(fresh)
    if not rows or missing:
        raise ValueError(f"重放覆盖不足：标注 {len(rows)} 条，缺规则预测 {missing['rules']} 条，"
                         f"缺有效 Agent 预测 {missing['agent']} 条")
    return rows


def gate(
    gold_rows: list[dict[str, Any]],
    *,
    rules_min_f1: float | None = None,
    agent_min_f1: float | None = None,
    min_samples: int | None = None,
) -> dict[str, Any]:
    """把评测结果变成可失败的检查项，用于 CI 门禁。

    阈值只设下界：指标变好不该让流水线变红，悄悄变差才该。
    样本量下限是必要的防作弊项——否则把 gold 集删到十几条也能刷出高分。
    """
    result = evaluate(gold_rows)
    checks: list[dict[str, Any]] = []

    if min_samples is not None:
        labeled = result["samples"]["labeled"]
        checks.append({
            "check": "min_samples",
            "actual": labeled,
            "min": min_samples,
            "status": "pass" if labeled >= min_samples else "fail",
        })

    for side, minimum in (("rules", rules_min_f1), ("agent", agent_min_f1)):
        if minimum is None:
            continue
        m = result["sides"][side]
        if not m.get("available", True):
            checks.append({
                "check": f"{side}_f1",
                "status": "skipped",
                "detail": "该侧未运行，无法校验",
            })
            continue
        checks.append({
            "check": f"{side}_f1",
            "actual": round(m["f1"], 4),
            "min": minimum,
            "status": "pass" if m["f1"] >= minimum else "fail",
        })

    return {
        "ok": all(check["status"] != "fail" for check in checks),
        "checks": checks,
        "result": result,
    }


def render_gate(report: dict[str, Any]) -> str:
    lines = ["# 评测门禁", "", "| 检查项 | 实测 | 下限 | 结论 |", "|---|---:|---:|---|"]
    for check in report["checks"]:
        actual = check.get("actual", "—")
        minimum = check.get("min", "—")
        verdict = {"pass": "通过", "fail": "未通过", "skipped": "跳过"}[check["status"]]
        detail = f"（{check['detail']}）" if check.get("detail") else ""
        lines.append(f"| {check['check']} | {actual} | {minimum} | {verdict}{detail} |")
    lines.append("")
    lines.append("门禁结果：" + ("通过" if report["ok"] else "**失败**"))
    return "\n".join(lines)


def _by_sector(labeled: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in labeled:
        grouped[row.get("sector") or "未分类"].append(row)
    out: dict[str, Any] = {}
    for sector, rows in sorted(grouped.items()):
        entry: dict[str, Any] = {}
        for side in SIDES:
            m = metrics(confusion(rows, side))
            entry[side] = {k: v for k, v in m.items()
                           if k in ("support", "precision", "recall", "f1")}
            entry[side]["available"] = m["support"] > 0
        out[sector] = entry
    return out


# ---------- 报告 ----------

def render_markdown(result: dict[str, Any]) -> str:
    if not result["samples"]["labeled"]:
        return "# Gold 集评测\n\n没有已标注样本，先填写 gold 字段（keep/drop）。\n"

    lines = ["# Gold 集评测", ""]
    s = result["samples"]
    lines += [
        f"- 入样 {s['total_rows']} 条，已标注 {s['labeled']} 条"
        f"（keep {s['keep']} / drop {s['drop']}），未标注 {s['unlabeled']} 条，"
        f"标不出 {s['unsure']} 条",
        f"- 两侧都跑过的配对样本 {s['paired']} 条",
        "",
        "| 侧 | Precision | Recall | F1 | 样本 |",
        "|---|---:|---:|---:|---:|",
    ]
    for side, label in (("agent", "Agent"), ("rules", "规则基线")):
        m = result["sides"][side]
        if not m.get("available", True):
            lines.append(f"| {label} | — | — | — | 未运行 |")
            continue
        lines.append(
            f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |"
        )
    d = result["delta"]
    unavailable = [side for side in SIDES if not result["sides"][side].get("available", True)]
    if unavailable:
        lines += [f"| **Δ（Agent − 规则）** | — | — | — | 有一侧未运行 |", ""]
    else:
        lines += [
            f"| **Δ（Agent − 规则）** | {d['precision']:+.3f} | {d['recall']:+.3f} | {d['f1']:+.3f} | |",
            "",
        ]
    m = result["mcnemar"]
    if not s["paired"]:
        lines += ["McNemar：无可配对样本，未做检验。", ""]
    else:
        lines += [
            f"McNemar：仅 Agent 判对 {m['b']} 条，仅规则判对 {m['c']} 条，"
            f"n={m['n']}，p={m['p_value']:.4f}（{m['method']}），"
            f"{'差异显著' if m['significant'] else '差异不显著'}。",
            "",
        ]
    if result.get("by_sector"):
        lines += ["## 按板块", "", "| 板块 | 样本 | Agent F1 | 规则 F1 | ΔF1 |", "|---|---:|---:|---:|---:|"]
        for sector, row in result["by_sector"].items():
            agent_f1 = row["agent"]["f1"] if row["agent"].get("available", True) else None
            rules_f1 = row["rules"]["f1"] if row["rules"].get("available", True) else None
            agent_cell = f"{agent_f1:.3f}" if agent_f1 is not None else "—"
            rules_cell = f"{rules_f1:.3f}" if rules_f1 is not None else "—"
            delta_cell = (
                f"{agent_f1 - rules_f1:+.3f}"
                if agent_f1 is not None and rules_f1 is not None else "—"
            )
            lines.append(
                f"| {sector} | {row['rules']['support']} | {agent_cell} | {rules_cell} | {delta_cell} |"
            )
        lines.append("")
    return "\n".join(lines)


# ---------- 检索与引用评测（Phase 4） ----------

RETRIEVAL_EVAL_PATH = DATA_DIR / "retrieval_eval.jsonl"
DEFAULT_RETRIEVAL_CANDIDATES = DATA_DIR / "gold_candidates.jsonl"
RETRIEVAL_K = 5
_CITATION_MARKER = re.compile(r"\[(\d+)\]")


def load_retrieval_eval(path: str | Path = RETRIEVAL_EVAL_PATH) -> list[dict[str, Any]]:
    """读取检索评测集：每行 {query, sector, expected_news_keys}。"""
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def evaluate_retrieval(
    rows: list[dict[str, Any]],
    retriever: Any,
    *,
    k: int = RETRIEVAL_K,
) -> dict[str, Any]:
    """检索指标：Recall@k、MRR、命中率（按板块拆解）。

    expected_news_keys 为期望命中的新闻主键（归一化链接）；一条查询可以标多个。
    `sector` 非空时把检索限制在该板块内，与线上 search_news 的用法一致。
    """
    by_sector: dict[str, list[dict[str, Any]]] = defaultdict(list)
    evaluated: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        query = str(row.get("query") or "").strip()
        expected = {str(key) for key in (row.get("expected_news_keys") or []) if str(key)}
        if not query or not expected:
            skipped += 1
            continue
        sector = str(row.get("sector") or "").strip() or None
        hits = retriever.search(query, sector=sector, limit=k)
        keys: list[str] = []
        for hit in hits:
            key = str(hit.get("news_key") or hit.get("link") or "")
            if key and key not in keys:
                keys.append(key)
        first_rank = next((i + 1 for i, key in enumerate(keys) if key in expected), None)
        recall = len(expected & set(keys[:k])) / len(expected)
        entry = {
            "id": row.get("id", ""),
            "query": query,
            "sector": sector or "",
            "recall": recall,
            "reciprocal_rank": 0.0 if first_rank is None else 1.0 / first_rank,
            "hit": first_rank is not None,
            "returned": len(keys),
        }
        evaluated.append(entry)
        by_sector[entry["sector"] or "未分类"].append(entry)

    samples = len(evaluated)

    def _aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(items)
        if not count:
            return {"samples": 0, "recall_at_k": None, "mrr": None, "hit_rate": None}
        return {
            "samples": count,
            "recall_at_k": sum(item["recall"] for item in items) / count,
            "mrr": sum(item["reciprocal_rank"] for item in items) / count,
            "hit_rate": sum(1 for item in items if item["hit"]) / count,
        }

    result = {"k": k, "aggregate": _aggregate(evaluated), "skipped": skipped,
              "by_sector": {sector: _aggregate(items) for sector, items in sorted(by_sector.items())}}
    result["samples"] = result["aggregate"]["samples"]
    return result


def render_retrieval(result: dict[str, Any]) -> str:
    agg = result["aggregate"]
    lines = [
        "# 检索评测",
        "",
        f"- 样本 {agg['samples']} 条（跳过 {result.get('skipped', 0)} 条），k={result['k']}",
        "",
        f"| Recall@{result['k']} | MRR | 命中率 |",
        "|---|---:|---:|",
    ]
    if not agg["samples"]:
        lines.append("| — | — | — |")
    else:
        lines.append(
            f"| {agg['recall_at_k']:.3f} | {agg['mrr']:.3f} | {agg['hit_rate']:.3f} |"
        )
    lines += ["", "## 按板块", "", f"| 板块 | 样本 | Recall@{result['k']} | MRR | 命中率 |",
              "|---|---:|---:|---:|---:|"]
    for sector, entry in result["by_sector"].items():
        if not entry["samples"]:
            continue
        lines.append(
            f"| {sector} | {entry['samples']} | {entry['recall_at_k']:.3f} "
            f"| {entry['mrr']:.3f} | {entry['hit_rate']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _citation_fields(record: dict[str, Any]) -> tuple[str, list[Any], list[Any]]:
    digest, snippets, cited = (record.get(key) for key in ("digest", "retrieval", "citations"))
    if digest is not None and not isinstance(digest, str):
        raise ValueError("trace 中 digest 必须是字符串")
    if any(value is not None and not isinstance(value, list) for value in (snippets, cited)):
        raise ValueError("trace 中 retrieval 和 citations 必须是列表")
    return digest or "", snippets or [], cited or []


def _snippet_at(snippets: list[Any], number: int) -> dict[str, Any]:
    if 1 <= number <= len(snippets) and isinstance(snippets[number - 1], dict):
        return snippets[number - 1]
    return {}


def _has_link(snippet: dict[str, Any]) -> bool:
    link = snippet.get("link")
    return isinstance(link, str) and bool(link.strip())


def evaluate_citations(trace: Any) -> dict[str, Any]:
    """校验标记和来源表的结构一致性，不判断片段是否支持结论。"""
    records = trace.values() if isinstance(trace, dict) else trace
    missing_digests = 0
    sectors = uncited = markers = valid_markers = citations = grounded = missing = 0
    for record in records:
        digest, snippets, cited = _citation_fields(record)
        numbers = [int(raw) for raw in _CITATION_MARKER.findall(digest)]
        if (not digest.strip() and not record.get("decisions_only")
                and record.get("pipeline") != "rules"
                and (record.get("kept") or record.get("kept_items") or record.get("digest_llm_call_log"))):
            missing_digests += 1
        sectors += bool(digest.strip())
        uncited += bool(digest.strip() and not numbers)
        markers += len(numbers)
        valid = [number for number in numbers if _has_link(_snippet_at(snippets, number))]
        valid_markers += len(valid)
        marker_indexes = set(valid)
        grounded_indexes: set[int] = set()
        for citation in cited:
            if not isinstance(citation, dict) or type(citation.get("index")) is not int:
                continue
            index = citation["index"]
            if index in marker_indexes and index not in grounded_indexes:
                snippet = _snippet_at(snippets, index)
                if (citation.get("link") == snippet["link"]
                        and citation.get("news_key", "") == snippet.get("news_key", "")):
                    grounded_indexes.add(index)
        citations += len(cited)
        grounded += len(grounded_indexes)
        missing += len(marker_indexes - grounded_indexes)
    return {
        "sectors": sectors,
        "uncited_sectors": uncited,
        "missing_digests": missing_digests,
        "markers": markers,
        "valid_markers": valid_markers,
        "citation_precision": (valid_markers / markers) if markers else None,
        "citations": citations,
        "grounded_citations": grounded,
        "grounding_rate": (grounded / citations) if citations else None,
        "missing_citations": missing,
    }


def citation_audit_rows(trace: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    """每个 [n] 出现一次即导出一行；保留原日报便于连同上下文人工判定。"""
    rows = []
    for (date, sector), record in sorted(trace.items()):
        digest, snippets, cited = _citation_fields(record)
        for occurrence, match in enumerate(_CITATION_MARKER.finditer(digest), 1):
            number = int(match[1])
            rows.append({
                "date": date, "sector": sector, "pipeline": record.get("pipeline", ""),
                "occurrence": occurrence, "index": number, "marker_offset": match.start(),
                "digest": digest, "retrieved_snippet": _snippet_at(snippets, number) or None,
                "citation_entries": [entry for entry in cited if isinstance(entry, dict)
                                     and type(entry.get("index")) is int and entry["index"] == number],
                "human_verdict": "", "human_note": "",
            })
    return rows


def run_offline_citation_smoke(path: str | Path) -> list[dict[str, Any]]:
    """运行真实检索和日报链路；只有模型回复固定，不读取任何供应商配置。"""
    from agent.graph import PIPELINE_REACT_ONLY, run_agent
    from rag.cache import QueryCache
    from rag.embed import FakeEmbedder
    from rag.index import index_jsonl
    from rag.retrieve import HybridRetriever, IdentityReranker
    from rag.store import RagStore
    from tools import digest, search_news

    candidates = load_candidates(path)
    if len(candidates) != 2 or any(len(items) != 2 for items in candidates.values()):
        raise ValueError("引用冒烟夹具必须有两个板块、各两条新闻")
    expected = {sector: {item["原文链接"] for item in items} for sector, items in candidates.items()}

    class ScriptedDecision:
        def complete(self, system_prompt, user_prompt, temperature=None):
            return '{"action":"final","kept_ids":["n0","n1"],"dropped":[]}'

    class ScriptedDigest:
        def complete(self, system_prompt, user_prompt):
            payload = json.loads(user_prompt)
            sources = payload.get("sources") or []
            if [s.get("n") for s in sources] != [1, 2] or not all(s.get("snippet") for s in sources):
                raise ValueError("日报提示未收到两条编号的检索片段")
            titles = {s.get("title") for s in sources}
            if not any(titles == {item["标题"] for item in items} for items in candidates.values()):
                raise ValueError("日报提示引用了夹具以外的新闻")
            return "离线演练：已收到第二条资料[2]。也已收到第一条资料[1]。"

    # 装配点为模块全局；运行后恢复调用者已有的配置（包括索引所有权）。
    old_verifier = digest._llm_verifier
    old_retriever, old_owns_store = search_news._retriever, search_news._owns_store
    date = "2026-12-15"  # 固定快照的评测标签，不读取当前时间。
    with RagStore(":memory:") as store:
        embedder = FakeEmbedder()
        index_jsonl(path, store, embedder)
        try:
            search_news.set_retriever(HybridRetriever(
                store, embedder, IdentityReranker(), cache=QueryCache(mode="off"),
            ))
            digest.set_llm_verifier(ScriptedDigest())
            report = run_agent(list(candidates), date, ScriptedDecision(), push=False,
                               pipeline=PIPELINE_REACT_ONLY, candidates_by_sector=candidates)
        finally:
            digest.set_llm_verifier(old_verifier)
            search_news._retriever, search_news._owns_store = old_retriever, old_owns_store
    if len(report.trace) != len(expected) or {row["sector"] for row in report.trace} != set(expected):
        raise ValueError("日报 trace 未覆盖离线夹具的全部板块")
    for row in report.trace:
        sector = row["sector"]
        if not row.get("replay") or row.get("agent_fallback") or row.get("llm_calls") != 1:
            raise ValueError(f"{sector} 未完成脚本化重放")
        text, snippets, _ = _citation_fields(row)
        if set(_CITATION_MARKER.findall(text)) != {"1", "2"}:
            raise ValueError(f"{sector} 未生成含 [1] 和 [2] 的日报")
        if len(snippets) != 2 or {_snippet_at(snippets, i).get("link") for i in (1, 2)} != expected[sector]:
            raise ValueError(f"{sector} 缺少预期夹具的检索片段")
    return [{**row, "date": date} for row in report.trace]


def render_citations(result: dict[str, Any]) -> str:
    precision = result.get("citation_precision")
    grounding = result.get("grounding_rate")
    lines = [
        "## 引用正确率（结构规则，不评估证据是否支持论断）",
        "",
        "| 板块数 | 标记数 | 有效标记 | 引用正确率 | 引用条目 | 可溯源 | 溯源率 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| {result['sectors']} | {result['markers']} | {result['valid_markers']} | "
        + (f"{precision:.3f}" if precision is not None else "—")
        + f" | {result['citations']} | {result['grounded_citations']} | "
        + (f"{grounding:.3f}" if grounding is not None else "—") + " |",
        "",
    ]
    return "\n".join(lines)


def build_retrieval_retriever(
    *,
    candidates_path: str | Path = DEFAULT_RETRIEVAL_CANDIDATES,
    embedder_name: str = "fake",
    index_path: str | Path | None = None,
) -> Any:
    """构造评测用检索器：优先读现有索引；否则用候选快照在内存里临时建索引。"""
    from rag.embed import BGE_M3Embedder, FakeEmbedder
    from rag.index import index_jsonl
    from rag.retrieve import HybridRetriever, get_reranker
    from rag.store import RagStore

    embedder = FakeEmbedder() if embedder_name == "fake" else BGE_M3Embedder()
    if index_path:
        store = RagStore(index_path)
    else:
        store = RagStore(":memory:")
        index_jsonl(candidates_path, store, embedder)
    return HybridRetriever(store, embedder, get_reranker())


def gate_retrieval_metrics(
    result: dict[str, Any],
    *,
    min_recall: float | None = None,
    min_samples: int | None = None,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    agg = result["aggregate"]
    if min_samples is not None:
        checks.append({
            "check": "retrieval_samples",
            "actual": agg["samples"],
            "min": min_samples,
            "status": "pass" if agg["samples"] >= min_samples else "fail",
        })
    if min_recall is not None:
        recall = agg.get("recall_at_k")
        if recall is None:
            checks.append({
                "check": f"retrieval_recall@{result['k']}",
                "status": "fail",
                "detail": "无可评测样本",
            })
        else:
            checks.append({
                "check": f"retrieval_recall@{result['k']}",
                "actual": round(recall, 4),
                "min": min_recall,
                "status": "pass" if recall >= min_recall else "fail",
            })
    return checks


def gate_citation_metrics(
    result: dict[str, Any],
    *,
    min_precision: float | None = None,
) -> list[dict[str, Any]]:
    if min_precision is None:
        return []
    precision = result.get("citation_precision")
    if precision is None:
        return [{"check": "citation_precision", "status": "fail", "detail": "无日报引用"}]
    issues = (result["citations"] - result["grounded_citations"]
              + result["missing_citations"] + result["uncited_sectors"]
              + result.get("missing_digests", 0))
    return [{
        "check": "citation_precision",
        "actual": round(precision, 4),
        "min": min_precision,
        "status": "pass" if precision >= min_precision else "fail",
    }, {
        "check": "citation_sources",
        "actual": issues,
        "status": "fail" if issues else "pass",
        "detail": "缺失或未标注的日报、缺失或不匹配的来源条目数；要求为 0",
    }]


# ---------- CLI ----------

def main() -> int:
    parser = argparse.ArgumentParser(description="Gold 集抽样与双侧评测")
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample", help="按板块分层抽样生成待标注 gold 集")
    sample.add_argument("--trace", nargs="+", default=["agent_trace.jsonl"])
    sample.add_argument("--out", default=str(GOLD_PATH))
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--both-rate", type=float, default=DEFAULT_SAMPLE_RATES["both"])
    sample.add_argument("--neither-rate", type=float, default=DEFAULT_SAMPLE_RATES["neither"])

    run = sub.add_parser("run", help="对已标注的 gold 集计算双侧指标")
    run.add_argument("--gold", default=str(GOLD_PATH))
    run.add_argument("--out", default="eval_report.md")

    backfill = sub.add_parser("backfill", help="把某档位的 Agent 预测回填到 gold 集")
    backfill.add_argument("--gold", default=str(GOLD_PATH))
    backfill.add_argument("--trace", nargs="+", required=True)
    backfill.add_argument("--pipeline", default="full")
    backfill.add_argument("--out", default=None, help="默认覆盖 --gold")

    check = sub.add_parser("gate", help="按阈值校验指标，未达标时以非零码退出（CI 用）")
    check.add_argument("--gold", default=str(GOLD_PATH))
    check.add_argument("--min-rules-f1", type=float, default=None)
    check.add_argument("--min-agent-f1", type=float, default=None)
    check.add_argument("--min-samples", type=int, default=None)
    check.add_argument("--trace", nargs="+", help="仅使用本次重放预测，要求完整覆盖")
    check.add_argument("--pipeline", default="full", help="--trace 对应的重放档位")
    check.add_argument("--retrieval-eval", default=None,
                       help=f"检索评测集路径（默认 {RETRIEVAL_EVAL_PATH}）")
    check.add_argument("--min-recall-at-5", type=float, default=None,
                       help="检索 Recall@5 下限，设置后自动运行检索评测")
    check.add_argument("--min-retrieval-samples", type=int, default=None)
    check.add_argument("--min-citation-precision", type=float, default=None,
                       help="日报引用正确率下限（规则判定）；需与 --trace 同用")
    check.add_argument("--candidates", default=str(DEFAULT_RETRIEVAL_CANDIDATES),
                       help="无 --index 时用于临时建索引的候选快照")
    check.add_argument("--index", default=None, help="已有 RAG SQLite 索引路径")
    check.add_argument("--embedder", default="fake", choices=["fake", "bge-m3"],
                       help="检索评测嵌入器，CI 用 fake")

    retrieval = sub.add_parser("retrieval", help="检索评测：Recall@5 / MRR / 命中率")
    retrieval.add_argument("--eval", default=str(RETRIEVAL_EVAL_PATH))
    retrieval.add_argument("--candidates", default=str(DEFAULT_RETRIEVAL_CANDIDATES))
    retrieval.add_argument("--embedder", default="fake", choices=["fake", "bge-m3"])
    retrieval.add_argument("--index", default=None)
    retrieval.add_argument("--k", type=int, default=RETRIEVAL_K)
    retrieval.add_argument("--out", default=None)

    smoke = sub.add_parser("citation-smoke", help="离线运行检索→日报→引用门禁（脚本化模型回复）")
    smoke.add_argument("--candidates", default=str(DATA_DIR / "citation_smoke_candidates.jsonl"))
    smoke.add_argument("--trace-out", help="输出本次冒烟 trace（JSONL）")

    audit = sub.add_parser("citation-audit", help="从已有 trace 导出带上下文和片段的人工抽检 JSONL")
    audit.add_argument("--trace", nargs="+", required=True)
    audit.add_argument("--out", required=True)
    audit.add_argument("--limit", type=int, help="抽检条数，默认导出全部")
    audit.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    if args.command == "sample":
        trace = load_trace(args.trace)
        rows = sample_gold(
            trace,
            rates={"both": args.both_rate, "neither": args.neither_rate},
            seed=args.seed,
        )
        path = save_gold(rows, args.out)
        counts = Counter(
            "both" if r["agent_kept"] and r["rules_kept"]
            else "agent_only" if r["agent_kept"]
            else "rules_only" if r["rules_kept"]
            else "neither"
            for r in rows
        )
        print(json.dumps({"out": str(path), "rows": len(rows), "cells": counts,
                          "sectors": len({r["sector"] for r in rows})},
                         ensure_ascii=False, indent=2))
        return 0

    if args.command == "backfill":
        result = apply_trace(
            load_gold(args.gold), load_trace(args.trace), pipeline=args.pipeline
        )
        path = save_gold(result["rows"], args.out or args.gold)
        print(json.dumps({"out": str(path), "pipeline": args.pipeline,
                          "filled": result["filled"], "missing": result["missing"]},
                         ensure_ascii=False, indent=2))
        return 0

    if args.command == "retrieval":
        rows = load_retrieval_eval(args.eval)
        retriever = build_retrieval_retriever(
            candidates_path=args.candidates, embedder_name=args.embedder,
            index_path=args.index,
        )
        result = evaluate_retrieval(rows, retriever, k=args.k)
        report = render_retrieval(result)
        if args.out:
            Path(args.out).write_text(report, encoding="utf-8")
        print(report)
        return 0

    if args.command == "citation-smoke":
        try:
            trace = run_offline_citation_smoke(args.candidates)
            result = evaluate_citations(trace)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"离线引用门禁失败：{exc}\n")
        if args.trace_out:
            save_gold(trace, args.trace_out)
        checks = gate_citation_metrics(result, min_precision=1.0)
        ok = all(check["status"] == "pass" for check in checks)
        print(render_citations(result))
        print(render_gate({"checks": checks, "ok": ok}))
        return 0 if ok else 1

    if args.command == "citation-audit":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit 必须为正整数")
        try:
            rows = citation_audit_rows(load_trace(args.trace))
            if not rows:
                raise ValueError("trace 中没有可抽检的 [n] 引用标记")
            if args.limit is not None and args.limit < len(rows):
                selected = sorted(random.Random(args.seed).sample(range(len(rows)), args.limit))
                rows = [rows[index] for index in selected]
            save_gold(rows, args.out)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"引用抽检导出失败：{exc}\n")
        print(f"导出 {len(rows)} 条引用（未评审）：{args.out}")
        return 0

    if args.command == "gate":
        gold = load_gold(args.gold)
        trace = None
        if args.trace:
            try:
                trace = load_trace(args.trace)
                gold = gate_replay_rows(gold, trace, pipeline=args.pipeline,
                                        require_agent=args.min_agent_f1 is not None)
            except (OSError, ValueError) as exc:
                parser.exit(1, f"评测门禁失败：{exc}\n")
        report = gate(
            gold,
            rules_min_f1=args.min_rules_f1,
            agent_min_f1=args.min_agent_f1,
            min_samples=args.min_samples,
        )
        extra_checks: list[dict[str, Any]] = []
        if args.min_recall_at_5 is not None or args.min_retrieval_samples is not None or args.retrieval_eval:
            retrieval_rows = load_retrieval_eval(args.retrieval_eval or RETRIEVAL_EVAL_PATH)
            retriever = build_retrieval_retriever(
                candidates_path=args.candidates, embedder_name=args.embedder,
                index_path=args.index,
            )
            extra_checks += gate_retrieval_metrics(
                evaluate_retrieval(retrieval_rows, retriever),
                min_recall=args.min_recall_at_5,
                min_samples=args.min_retrieval_samples,
            )
        if args.min_citation_precision is not None:
            if trace is None:
                parser.exit(1, "引用门禁需要同时提供 --trace\n")
            extra_checks += gate_citation_metrics(
                evaluate_citations(trace), min_precision=args.min_citation_precision
            )
        if extra_checks:
            report["checks"] += extra_checks
            report["ok"] = all(check["status"] != "fail" for check in report["checks"])
        print(render_gate(report))
        return 0 if report["ok"] else 1

    gold = load_gold(args.gold)
    pipelines = {row.get("pipeline") or "full" for row in gold}
    # 含多档位时主表取 full，并附上消融对比
    result = evaluate(gold, pipeline="full" if "full" in pipelines else None)
    report = render_markdown(result)
    if len(pipelines) > 1:
        report += "\n" + render_ablation(compare_pipelines(gold))
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
