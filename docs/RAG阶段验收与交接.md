# stock_news RAG 改造：完成情况、结果与后续计划

> 记录日期：2026-12-18。范围：原执行计划 Phase 0–5。
> 代码已提交并推送到 GitHub `Jaco-Yijie/stock_news` 的 `main` 分支，提交 `e86a875`（`feat: 完成 RAG 索引检索、Agent 引用、评测门禁与成本时延优化`）。
> 详细实验数据见[评测报告 §13–16](EVAL.md#L443-L623)，使用与配置见 [README](../README.md#L253-L324)。

## 1. 一页结论

- **已交付并推送**：LLM 用量与时延埋点、本地新闻索引、混合检索、Agent 工具与日报引用、检索/引用结构门禁、两级结果缓存、标准与精简档的真实模型对照。推送前本地复验 **466 项测试通过**，离线引用冒烟、规则与检索门禁均通过。
- **默认配置**：标准决策链（Planner → Executor → Critic）+ BGE-M3 嵌入 + identity 重排 + L1 精确缓存。精简提示（`--compact`）、两级语义缓存、检索上下文压缩、去 Planner 均为可选实验，**未默认启用**。
- **Phase 5 未全部验收**：精简档已测出质量下滑，未替换默认；「去 Planner」组缺 147 条有效预测，完整日报只成功 5/8 板块。用户报告豆包账户恢复后，使用项目现有 `.env` 配置发起一次小请求，供应商仍返回 **HTTP 403 `AccountOverdueError`**，未启动批量重放，随后按用户要求暂停处理 API 侧问题。**需要核对本地 API Key 关联的火山引擎账户及模型端点的账务状态。**
- **其他未闭环项**：自然决策中 RAG 是否改善分类、引文正文是否支持日报事实、Streamlit 刷新入口是否自动维护索引，均需按第 4 节补验，不能写成已在生产链路闭环。
- 全程未发送 Telegram 推送；价格表为占位参考价，不是供应商账单。

## 2. Phase 0–5：做了什么、为什么、有什么好处

| 阶段 | 已完成及证据 | 为什么这么做 | 做完带来的好处 |
|---|---|---|---|
| **0 · 埋点与基线** | [LLM 传输层](../llm_provider.py)记录模型、用量、耗时、重试、成功状态；[指标工具](../agent/metrics.py)读取 trace，决策与日报分账；固定 295 条完成初始与标准档复测。 | 没有统一度量就无法判断优化是否真实，也无法在质量退步时及时发现；失败请求和重试也必须记录，否则日志会“凭空变好”。 | 每次调用可追溯到模型、token、时延、重试；优化前后能同口径对比；决策与日报能分别算钱，避免把局部数据当整链路成本。 |
| **1 · 切分与索引** | [切分](../rag/chunk.py)标题＋正文，目标 300–500 字、默认重叠 80 字，保留链接/板块元数据；[嵌入](../rag/embed.py)支持本地 BGE-M3 与离线 Fake；[SQLite](../rag/store.py)按归一化链接、内容和模型识别重复或更新；[索引 CLI](../rag/index.py)可从快照/缓存建库；[刷新模块](../refresh.py)可注入索引与嵌入器并有重复跳过测试。实测索引 294 篇去重新闻。 | 按句切分、保留重叠避免关键结论被切断；标题拼进每块，避免正文脱离主体；SQLite + FTS5 零运维、单文件，适合当前数据量；Fake 嵌入让 CI 不下载模型也能测逻辑。 | 新闻正文可离线检索，重复新闻不重复嵌入；模型或内容变化能正确更新；测试不依赖外部服务，CI 稳定且快。**未实现原计划的 HNSW/sqlite-vec**，pgvector 为升级项；当前 [Streamlit 刷新入口](../main.py#L1307-L1345)未注入索引依赖，UI 刷新后不会自动维护索引。 |
| **2 · 混合检索** | [检索](../rag/retrieve.py)先按板块/日期过滤，再取向量 Top 20 与 FTS5/BM25 Top 20，RRF 融合 Top 10，最后取 Top 5；BGE 重排可选，默认 identity。 | 关键词擅长精确实体/数字，向量补语义召回，RRF 融合避免直接比较两路不可比的分数；先过滤再检索保证结果符合板块/日期；查询改写先不加，避免每查一次多付一次模型调用。 | 标题查询 Recall@5 达 98.44%，自然语言小样本 93.94%；无需额外 LLM 调用；重排实测更慢且 MRR 更低，保留 identity 避免无收益的时延成本。 |
| **3 · Agent 与日报引用** | [search_news](../tools/search_news.py)进入 Executor 只读工具白名单；[Agent](../agent/graph.py)记录检索 trace，未检索时日报可自动补检；[日报工具](../tools/digest.py)输出 `[n]` 编号与来源链接，推送附来源。决策温度保持 0。 | 分类拿不准时用检索正文/历史补证据；日报所有论断要求标注来源便于核查；温度 0 提高可复现性；只读工具和错误收敛为 `error` 字段保证安全失败。 | 日报证据可回溯到具体片段与链接，引用结构与来源可自动校验；决策过程有 trace 可复查；真实模型输出不再只能“看起来对”。限制：Critic 不直接调工具，自然重放中 Executor 未主动调用 `search_news`，决策增益尚未证实。 |
| **4 · 评测与门禁** | 64 条标题查询集、11 条自然语言查询集、规则/真实 Agent 分类门禁、`no-rag` 消融、创新药拆分、离线引用冒烟、引用抽检导出，并做过一次助手证据核对。 | 固定快照才能公平对比，否则抓取变化混入模型效果；门禁设下界防止悄悄退化；引用结构可自动校验，但“是否支持结论”必须单独抽检；Fake 只用于 CI 回归。 | 每次改动有可失败的自动检查：规则 F1、Agent F1、检索 Recall、引用结构；能区分“引用编号对”和“正文真支持”；创新药和 `no-rag` 结果防止把无关差异误归因于 RAG。**独立人工复核与可复用语义判定仍未完成**，还缺跨日与真实用户查询。 |
| **5 · 成本与时延** | [缓存](../rag/cache.py)与分段计时、[检索基准](../agent/bench_rag.py)、[工具输入 token 对照](../agent/bench_search_tokens.py)、[重放质量对照](../agent/compare_runs.py)、标准与精简档实测、日报分账已落地。 | 先测局部再测整链路；缓存只在语义等价可控时启用，避免为了省耗时改错排序；优化必须同时过质量门槛，否则省下的 token 不值得。 | 实测：完全重复查询热缓存检索 P95 从 30.505 ms 降到 0.029 ms，Top 5 不变，默认开启 L1；语义 L2 无稳定加速且有排序变化，默认关闭。精简档 token 省 13.9% 但 F1 降 2.44 个百分点，因此拒绝上线，用数据挡住“更便宜但更差”的改动。去 Planner 与完整日报因账务错误中断，调用链优化与日成本未闭环。 |

## 3. 实测结果数据账本

### 3.1 效率与决策质量（真实豆包）

使用 2026-12-15 固定快照，295 条、8 个板块、模型 `doubao-seed-2-0-pro-260215`，决策温度 0，均不推送。`--decisions-only` 不含日报生成或实时抓取。P50/P95 按**单板块**计算，不是整个八板块任务的墙钟时间。成本按[参考价表](../data/model_prices.json)估算：输入 ¥0.0008/千 token、输出 ¥0.002/千 token；不等于账单。

| 纯决策口径 | 调用 | 输入 / 输出 / 合计 token | 单板块 P50 / P95 | 8 板块参考费用 | Precision / Recall / F1 |
|---|---:|---:|---:|---:|---:|
| Phase 0 初始基线 | 24 | 44,925 / 32,012 / 76,937 | 70.53 / 89.77 s | ¥0.1000 | 不与其他运行的 F1 拼接 |
| Phase 5 标准档复测 | 24 | 45,874 / 32,142 / 78,016 | 71.39 / 93.16 s | ¥0.1010 | 0.9502 / 0.9363 / **0.9432** |
| Phase 5 `full --compact` | 24 | 40,635 / 26,539 / 67,174 | 57.94 / 85.83 s | ¥0.0856 | 0.8722 / 0.9706 / **0.9188** |

- Phase 0 平均单板块 71.226 s；单次模型平均/P50/P95 为 23.739/17.484/47.503 s，重试 1/24（4.17%），无工具调用。标准复测与精简档均无失败、无重试、无规则兜底、无自然 `search_news` 调用。
- 精简相对同期标准档：输入 −11.4%，输出 −17.4%，总 token **−13.9%**，参考费用 **−15.2%**，单板块 P50/P95 −18.8%/−7.9%。标准档 TP/FP/FN/TN 为 **191/10/13/81**，精简档为 **198/29/6/62**；逐条 10 条改对、22 条改错，McNemar 校正 p≈0.052。相对 F1 −2.44 个百分点，超过 1 个百分点容限，**不替换默认档**。组间执行有重叠、每组一轮且仅 8 个板块延迟样本，这些百分比不是稳定生产承诺。
- `no-planner --compact` 部分结果**无效**：4 个板块规则兜底，另有一处 Critic 调用失败，缺 147 条有效预测。不能用这组低耗时或低 token 与有效组比较。

### 3.2 检索质量、性能及缓存

真实嵌入实验使用同一份 294 篇本地索引。Recall@5 是标注目标进入前五的比例；MRR@5 衡量第一个命中的排名；命中率是至少命中一个目标的查询比例。Fake 用于离线 CI。

| 评测集 | 配置 | Recall@5 | MRR@5 | 命中率 |
|---|---|---:|---:|---:|
| 64 条标题同源查询 | Fake / identity | 0.9688 | 0.927 | 0.969 |
| 64 条标题同源查询 | BGE-M3 / identity | 0.9844 | 0.9505 | 0.9844 |
| 64 条标题同源查询 | BGE-M3 / BGE reranker-base | 0.9844 | 0.9089 | 0.9844 |
| 11 条自然语言查询（同一快照） | Fake / identity | 0.7576 | 0.727 | 0.818 |
| 11 条自然语言查询（同一快照） | BGE-M3 / identity | 0.9394 | 0.864 | 1.000 |

重排原实现可能只看到截断正文，Recall@5/MRR 曾为 0.891/0.596；补上标题后召回恢复，但未超过 identity。64 条无缓存查询中，identity 总 P50/P95 为 **24.055/30.505 ms**，BGE 重排总 P50/P95 为 **110.005/155.266 ms**（其中重排 **80.584/102.459 ms**）。按 identity 原始查询平均耗时拆分：嵌入 **20.643 ms**、向量 **4.562 ms**、关键词 **0.457 ms**、RRF **0.021 ms**、identity 重排 **<0.001 ms**。这些是本机检索时间，不是 Agent 端到端时间。

| 查询与结果缓存状态（每组 64 条，模型已预热） | L1 / L2 命中 | P50 / P95 ms | Recall@5 / MRR@5 | 同输入 Top 5 变化条数 |
|---|---:|---:|---:|---:|
| 原始，无缓存 | — | 24.055 / 30.505 | 0.9844 / 0.9505 | 基准 |
| 原始，L1 冷 | 0 / 0 | 26.335 / 60.767 | 0.9844 / 0.9505 | 0 |
| 完全重复，L1 热 | 64 / 0 | 0.009 / 0.029 | 0.9844 / 0.9505 | 0 |
| 原始，两级冷 | 0 / 0 | 24.239 / 30.154 | 0.9844 / 0.9505 | 0 |
| 完全重复，两级热 | 64 / 0 | 0.010 / 0.019 | 0.9844 / 0.9505 | 0 |
| 加“请问…？”外壳，无缓存 | — | 25.313 / 30.305 | 0.9844 / 0.8815 | 基准 |
| 近重复，L1 | 0 / 0 | 23.536 / 26.792 | 0.9844 / 0.8815 | 0 |
| 近重复，两级 | 0 / 20 | 23.576 / 29.466 | 0.9844 / 0.8932 | 11 |

**为什么默认只开 L1**：完全重复时 L1 跳过嵌入、检索和重排，热缓存 P95 降约 99.9%，Top 5 不变；100% 命中来自重复重放，不代表线上流量。L2 命中 20/64（31.25%），仍需嵌入，平均 25.722 ms 对比无缓存 25.573 ms，没有稳定提速，且 11 条结果或顺序变化。缓存按板块、日期、配置等隔离，索引写入触发失效，默认进程内 LRU 256 条、TTL 300 秒、L2 阈值 0.97；公司、代码、正负值与否定等边界有离线回归测试。L1 冷组尾时延波动未归因，不把一次记录解释为稳定回归。

### 3.3 RAG 消融、工具输入与真实日报

| 检验 | 已有数据 | 能得出／不能得出的结论 |
|---|---|---|
| Phase 4 `full` / `no-rag`（295 条） | `full` P/R/F1：0.9471/0.9657/0.9563，TP/FP/FN/TN 197/11/7/80；`no-rag`：0.9289/0.9608/0.9446，196/15/8/76 | F1 差 1.17 个百分点，但 `full` Executor 没实际调检索，不能说 RAG 提高了分类 F1。 |
| 创新药（37 条） | Phase 4 `full` F1 0.9667（29/2/0/6），`no-rag` F1 0.9310（27/2/2/6）；Phase 5 标准复测 F1 0.9310，另一次 `no-rag` F1 0.9474（27/1/2/7） | 批次间方向可变，未证实检索改善创新药决策；不能把旧版本的 −0.293 直接与这里相减。 |
| 同一工具结果的输入 token（创新药、真实豆包、5 条检索结果） | 不加观察 **3,948**；原格式 **4,412**（+464）；紧凑格式 **4,230**（+282），少 **182** 输入 token（观察增量 −39.2%） | 隔离的是一个样本的输入格式；不是自动调用频率、额外一轮的完整成本、上下文质量等价或线上收益。 |
| 真实日报完整重放尝试 | 成功 **5/8**（人工智能、储能、创新药、半导体芯片、新能源汽车）；机器人、银行、黄金失败。成功五板块的决策 15 次 / 49,038 token / ¥0.0628，生成 5 次 / 15,686 token / ¥0.0195，合计 **64,724 token / ¥0.0822**，成功板块均价约 ¥0.0164 | 只报告成功子集；**不能外推全日成本**。该五板块端到端 P50/P95 **97.89/118.20 s**，日报生成工具 P50/P95 **17.83/27.90 s**。8 板块尝试共记录 24 次自动补检、0 次缓存命中，不是线上命中率。 |
| 引用结构与正文证据 | Phase 4 40 条补检片段、**33/33** 正文标记可解析、**31/31** 来源匹配；Phase 5 成功日报 **23/23** 标记、**21/21** 来源；离线冒烟 **4/4** 标记、**4/4** 来源。旧日报抽 8 句，助手判 **4 完全支持、4 部分支持、0 完全不支持** | 链接正确不代表论断真实。部分案例把上日变动写成“今日”，或被引正文不含标题里的数字/推断。8 句不是人工评审，也不估算全量忠实度。 |

### 3.4 验收门禁

| 门禁 | 实测 | 阈值／结论 |
|---|---:|---|
| 本地全量 pytest | **466 通过** | 提交 `e86a875` 前复跑，通过 |
| 固定快照规则 F1 | **0.8176**（295 条） | ≥0.80、样本 ≥295，通过 |
| 标准真实 Agent F1 | **0.9432**（295 条） | ≥0.90、完整新预测，通过 |
| 精简档相对质量 | **−2.44 pp** | 允许下降 ≤1 pp，未通过 |
| Fake 标题查询 Recall@5 | **0.9688**（64 条） | ≥0.70、样本 ≥50，通过 |
| Fake 自然查询 Recall@5 | **0.7576**（11 条） | ≥0.60、样本 ≥11，通过 |
| 离线引用冒烟 | **4/4 + 4/4** | 缺日报、缺引用或来源不匹配应失败；本次通过 |

[常规 CI](../.github/workflows/ci.yml) 做离线测试和引用冒烟；真实 Agent 定期工作流只做决策，避免在每次 PR 调用付费日报。引用冒烟复用生产检索、日报组装与提取代码，但模型回复由脚本提供。

## 4. 尚未完成的事项，以及怎么完成

### P0 · 豆包 API 可用后补齐（当前阻塞）

**当前状态**：用户报告账户恢复后，用项目 `.env` 现有配置向同一模型 `doubao-seed-2-0-pro-260215` 发一次小请求，仍返回 HTTP 403 `AccountOverdueError`。未启动批量重放；用户已要求先不处理 API 问题。恢复前需核对本地 API Key 是否属于刚恢复的火山引擎账户，必要时在火山方舟控制台用同一把 Key、同一模型发测试请求。

1. **验证可用性**：恢复后先发一次小请求，要求 HTTP 成功且有非空 usage；若仍为 403/欠费则停止，不重复请求、不绕过计费、不换模型与旧基线混算。不要记录凭据。
2. **隔离 Planner 的真实贡献**：重跑 `no-planner --compact`，与同口径 `full --compact` 对照（才能只归因于 Planner），再与标准 `full` 对照判断上线价值。要求 295/295 覆盖、无规则兜底、无供应商调用失败；至少 F1 ≥ 0.90 且相对同期标准档下降 ≤ 1 个百分点，同时看 Precision、Recall、误保留和创新药板块。精简档自身未过门槛，去 Planner 不是默认替换方案；也可按同样方法做标准提示下的 `full` vs `no-planner`。首轮合格后再交替顺序多轮复测，报告尾时延波动。
3. **重跑 8 板块完整日报**：标准档、同一快照、`--dry-run`、不要加 `--decisions-only` 或 `--push`。要求 8/8 有日报、决策与日报均无失败/兜底、两类 usage 可追溯、引用编号与来源正确。用实际 8 板块调用量算“单次八板块日报参考费用”，只有业务明确每天运行一次且价格校准后才给日成本；不含实时抓取、Telegram、基础设施和失败请求可能的账单费用。

```bash
# 仓库根目录，已激活 Python 环境；真实模型配置事先安全注入。
export RAG_EMBEDDER=bge-m3 RAG_RERANKER=identity RAG_CACHE_MODE=exact RAG_COMPACT_CONTEXT=0
# 已有本地 BGE 权重时可加：export HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1
# 用新目录，run_agent 会追加 trace，不能混用多轮。
runs=$(mktemp -d)
python -m agent.run_agent --replay data/gold_candidates.jsonl --date 2026-12-15 \
  --pipeline full --compare --decisions-only --trace-out "$runs/standard.jsonl"
python -m agent.run_agent --replay data/gold_candidates.jsonl --date 2026-12-15 \
  --pipeline full --compact --compare --decisions-only --trace-out "$runs/compact.jsonl"
python -m agent.run_agent --replay data/gold_candidates.jsonl --date 2026-12-15 \
  --pipeline no-planner --compact --compare --decisions-only --trace-out "$runs/no-planner.jsonl"
python -m agent.compare_runs --baseline "$runs/compact.jsonl" --trial "$runs/no-planner.jsonl"
python -m agent.compare_runs --baseline "$runs/standard.jsonl" --trial "$runs/no-planner.jsonl"

python -m agent.run_agent --replay data/gold_candidates.jsonl --date 2026-12-15 \
  --pipeline full --compare --dry-run --trace-out "$runs/digest.jsonl"
python -m agent.metrics --trace "$runs/digest.jsonl" --json-out "$runs/digest-metrics.json"
python -m agent.eval gate --trace "$runs/digest.jsonl" --pipeline full \
  --min-samples 295 --min-rules-f1 0.80 --min-agent-f1 0.90 --min-citation-precision 0.90
python -m agent.eval citation-audit --trace "$runs/digest.jsonl" \
  --out "$runs/citation-audit.jsonl" --limit 20 --seed 20261218
```

CLI 退出 0 不代表上游每个请求成功：需复核 trace 中 `agent_fallback`、`llm_call_log`、`digest_llm_call_log` 的 `ok` 与用量，以及 8 个板块是否都有 `digest`。`compare_runs` 能拒绝覆盖不足，但不能替代逐阶段错误复查。

### P1 · 质量与部署证据

| 待办 | 如何完成、为什么、何时算完成 |
|---|---|
| **引用语义验收** | 对完整真实日报用固定种子抽样，用 `citation-audit` 导出标记与片段；人工逐句标“完全支持 / 部分支持 / 不支持”，核对实体、日期、数字、语气及多编号的联合证据。如加 LLM 判定，先用独立人工样本校准一致性。重点修复“数字只在标题”“预测写成事实”“昨日写成今日”，修复后在另一次真实输出复测。分别报告结构与语义结果，不能用 4/4 脚本冒烟替代人工数据。 |
| **检验 RAG 的决策价值** | 新增独立样本：标题/摘要不足以判断，但检索正文或历史可解歧；覆盖创新药、跨日、金融实体/数字边界。冻结标注和索引后对比 `full` / `no-rag`，记录自然工具调用、命中证据和相邻轮输入差，分开报告未调工具与实际调工具的案例。可另加要求调工具的受控组，但不能当自然触发率。现有 295 条只作回归，不反复调提示后声称泛化。 |
| **刷新入口自动维护索引** | 若部署要求 UI 自动刷新检索，在真实运行入口装配 rag store 与 embedder；优先在新闻缓存保存成功后再索引，避免未持久化的结果先入库。索引失败需可见、可重建，且不破坏主缓存。验证新增可查、重复不重算、更新使旧检索缓存失效、存储/索引失败可回退。当前可用索引 CLI 人工维护。 |
| **费用校准与证据归档** | 用供应商账单实际单价重算成本；保存各组独立 trace、汇总与样本/代码版本（含新闻正文的日志注意不入库）。后续改动继续离线复跑并提交，保持远程与本地一致。 |

### P2 · 有证据后再做，不作为当前默认项

- **HNSW、sqlite-vec、pgvector**：当前 SQLite FTS5 + 向量扫描满足小库；先测真实索引规模与耗时，若扫描成为瓶颈，再用真实语料验证 ANN 的 Recall 损失、构建成本与更新一致性。pgvector 为原计划升级项。
- **语义缓存（L2）默认开启、查询改写、Critic 直接调工具、板块并发**：均需单独测量。L2 必须在代表性查询上评估误用与净延迟，不能用合成 31.25% 或热重放 100% 作为上线理由；并发需对照供应商限流、成本与实际全任务墙钟时间。

## 5. 离线复现与证据位置

```bash
# 不调用付费模型；在仓库根目录执行。
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RAG_EMBEDDER=fake RAG_RERANKER=identity python -m pytest -q
python -m agent.eval citation-smoke
rules_trace=$(mktemp)
python -m agent.run_agent --replay data/gold_candidates.jsonl --pipeline rules \
  --compare --decisions-only --date 2026-12-15 --trace-out "$rules_trace"
python -m agent.eval gate --trace "$rules_trace" --pipeline rules --min-samples 295 --min-rules-f1 0.80
RAG_CACHE_MODE=off RAG_RERANKER=identity python -m agent.eval gate \
  --min-recall-at-5 0.70 --min-retrieval-samples 50 --embedder fake
RAG_CACHE_MODE=off RAG_RERANKER=identity python -m agent.eval gate \
  --retrieval-eval data/retrieval_eval_natural.jsonl --min-recall-at-5 0.60 \
  --min-retrieval-samples 11 --embedder fake
# 已有 BGE-M3 权重、本地索引与 sentence-transformers 时：
HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1 RAG_RERANKER=identity \
  python -m agent.bench_rag --index data/rag_index.sqlite3
```

- 已入库输入：[候选快照](../data/gold_candidates.jsonl)、[Gold 标签](../data/gold_set.jsonl)、[64 条标题检索集](../data/retrieval_eval.jsonl)、[11 条自然语言检索集](../data/retrieval_eval_natural.jsonl)、[引用冒烟夹具](../data/citation_smoke_candidates.jsonl)。索引 `data/rag_index.sqlite3`、`.env`、`.hf_cache`、`.venv` 与含新闻正文的 trace 均为本地忽略文件，不随仓库分发；需要时用 [README 建库命令](../README.md#L264-L278)从同一候选快照生成。
- 历史原始证据（本机已核实存在）：[Phase 4 full trace](../.phase4_full_trace.jsonl)、[Phase 4 no-rag trace](../.phase4_norag_trace.jsonl) 为 Git 忽略的本地产物。Phase 5 的[标准档 trace](</var/folders/49/0gsh696s3_1dbcwtwz5x_nq00000gn/T/stock-phase5.VUA0K5GvR5/baseline.jsonl>)、[精简档 trace](</var/folders/49/0gsh696s3_1dbcwtwz5x_nq00000gn/T/stock-phase5.VUA0K5GvR5/compact.jsonl>)、[日报部分重放 trace](</var/folders/49/0gsh696s3_1dbcwtwz5x_nq00000gn/T/stock-phase5.VUA0K5GvR5/full-digest.jsonl>) 等实验产物在系统临时目录，可能被清理。[评测报告](EVAL.md#L443-L623)与本页保留可长期阅读的汇总和重跑口径。
- 对外只使用已验证表述： “本地 BGE-M3 在 64 条标题查询中 Recall@5 为 98.44%，在 11 条自然语言查询小样本中为 93.94%；64 条完全重复查询热缓存 P95 由 30.505 ms 降至 0.029 ms，Top 5 不变。”不要写成线上命中率、完整日报降本，或把未过质量门禁的精简档收益写成已上线结果。
