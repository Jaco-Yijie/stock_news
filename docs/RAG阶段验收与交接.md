# stock_news RAG 改造：阶段验收与交接

> 记录日期：2026-12-18。范围：原执行计划 Phase 0–5。本页给出状态、实测数据、决策理由和可执行的收尾步骤；详细实验出处见[评测报告 §13–16](EVAL.md#L443-L623)，配置与使用见 [README](../README.md#L253-L324)。

## 1. 一页结论

- **已交付**：LLM 用量与时延埋点、本地新闻索引、混合检索、Agent 工具与日报引用、检索和引用结构门禁、两级结果缓存、标准与精简档的真实模型对照。最终本地复验 **466 项测试通过**。
- **默认配置保持标准决策链（Planner → Executor → Critic）+ BGE-M3 + identity 重排 + L1 精确缓存**。L2 语义缓存、检索上下文压缩、精简提示与去 Planner 均为可选实验，未默认启用。
- **Phase 5 未全部验收**：用户报告账户恢复后，使用项目现有配置重新发起一次小请求，豆包端仍返回 HTTP 403 `AccountOverdueError`，因此未启动批量重放。需核对本地 API Key 关联的火山引擎账户及模型端点的账务状态。去 Planner 组缺 147 条有效决策预测；完整日报只成功 5/8 板块。账户恢复后须补测，不能用失败请求的零 token、快速返回或部分日报来表示优化收益。
- **还需分开验收**：自然决策中 RAG 是否能改善分类、引文正文是否支持日报事实、刷新入口是否自动维护索引。已有离线证据或接口，但不能把这些写成已经在生产链路闭环。
- 未发送 Telegram 推送，未提交或推送 Git。当前改动仍在 `main` 工作区，有新增的未跟踪源文件与评测数据；最新已提交基线是 `2e79781`，**不是本轮交付版本**。

## 2. Phase 0–5 完成清单：做了什么、为什么

| 阶段 | 已完成及证据 | 为什么这样执行／尚未完成 |
|---|---|---|
| **0 · 埋点与基线** | 在 [LLM 传输层](../llm_provider.py)记录模型、用量、耗时、重试与成功状态；[指标工具](../agent/metrics.py)读取 trace，决策和日报分账。固定 295 条完成初始基线及标准档复测。 | 先测再优化；失败与重试也影响时延，不能从日志消失。单价是占位参考，未按供应商账单校准。 |
| **1 · 切分与索引** | [切分](../rag/chunk.py)用标题＋正文，目标 300–500 字、默认重叠 80 字，保留链接、板块等元数据；[嵌入](../rag/embed.py)支持本地 BGE-M3 和离线测试 Fake；[SQLite](../rag/store.py)按归一化链接、内容和模型识别重复或更新；[索引 CLI](../rag/index.py)可从快照/缓存建库；[刷新模块](../refresh.py)支持注入索引和嵌入器，集成测试覆盖跳过重复。实测库 294 篇去重新闻。 | 小库先用 SQLite FTS5 与余弦扫描，避免引入服务运维。**原计划的 HNSW/sqlite-vec 未实现**；pgvector 延后。当前 [Streamlit 刷新入口](../main.py#L1307-L1345)未注入这两个依赖，不能宣称 UI 刷新后默认自动更新索引。 |
| **2 · 混合检索** | [检索实现](../rag/retrieve.py)先按板块/日期过滤，再取向量 Top 20 和 FTS5/BM25 Top 20，RRF 融合 Top 10，最后取 Top 5；BGE 重排可选，默认 identity（不改变融合顺序）。 | 关键词更适合精确实体，向量补召回，融合不用直接比较两路分数。实测 BGE 重排更慢且 MRR 更低；先不加需额外 LLM 调用的查询改写。 |
| **3 · Agent 与日报引用** | [search_news](../tools/search_news.py)进入 Executor 只读工具白名单；[Agent](../agent/graph.py)能存检索 trace，未检索时日报可自动补检；[日报工具](../tools/digest.py)输出 `[n]` 和来源链接。决策温度保持 0；脚本测试实际走了工具调用与溯源。 | 将“主动检索帮助决策”和“自动补检提供日报证据”分开统计。Critic 仍为单次复核，不直接调 `search_news`；自然真实重放未观察到 Executor 主动检索，决策增益尚未证实。 |
| **4 · 评测与门禁** | 有 64 条标题查询、11 条自然语言查询、规则与真实 Agent 分类门禁、`no-rag` 消融、创新药拆分、离线引用冒烟和引用抽检导出。已做一次助手证据核对。 | 固定快照才能公平对比；Fake 只保障 CI 回归，不等于真实语义质量。**原计划的独立人工复核及可复用语义判定仍未完成**；还缺跨日与真实用户查询。 |
| **5 · 成本与时延** | [缓存](../rag/cache.py)和分段计时、[检索基准](../agent/bench_rag.py)、[工具输入 token 对照](../agent/bench_search_tokens.py)、[重放质量对照](../agent/compare_runs.py)、标准与精简档实测、日报分账已落地。 | 先测局部，再看整链路；优化必须过质量门槛。精简档更便宜但未过相对 F1 门禁。去 Planner 与完整日报因账务错误中断，日成本及调用链优化结论未闭环。 |

## 3. 实测数据账本

### 3.1 效率与决策质量（真实豆包）

使用 2026-12-15 固定快照，295 条、8 个板块、模型 `doubao-seed-2-0-pro-260215`，决策温度 0，均不推送。`--decisions-only` 不含日报生成或实时抓取。P50/P95 按**单板块**计算，不是整个八板块任务的墙钟时间。成本按[参考价表](../data/model_prices.json)估算：输入 ¥0.0008/千 token、输出 ¥0.002/千 token；不等于账单。

| 纯决策口径 | 调用 | 输入 / 输出 / 合计 token | 单板块 P50 / P95 | 8 板块参考费用 | Precision / Recall / F1 |
|---|---:|---:|---:|---:|---:|
| Phase 0 初始基线 | 24 | 44,925 / 32,012 / 76,937 | 70.53 / 89.77 s | ¥0.1000 | 本表不把该次用量与其他运行的 F1 拼接 |
| Phase 5 标准档复测 | 24 | 45,874 / 32,142 / 78,016 | 71.39 / 93.16 s | ¥0.1010 | 0.9502 / 0.9363 / **0.9432** |
| Phase 5 `full --compact` | 24 | 40,635 / 26,539 / 67,174 | 57.94 / 85.83 s | ¥0.0856 | 0.8722 / 0.9706 / **0.9188** |

- Phase 0 平均单板块 71.226 s；单次模型平均/P50/P95 为 23.739/17.484/47.503 s，重试 1/24（4.17%），无工具调用。标准复测与精简档均无失败、无重试、无规则兜底、无自然 `search_news` 调用。
- 精简相对同期标准档：输入 −11.4%，输出 −17.4%，总 token **−13.9%**，参考费用 **−15.2%**，单板块 P50/P95 −18.8%/−7.9%。标准档 TP/FP/FN/TN 为 **191/10/13/81**，精简档为 **198/29/6/62**；逐条 10 条改对、22 条改错，McNemar 校正 p≈0.052。相对 F1 −2.44 个百分点，超过 1 个百分点容限，**不替换默认档**。组间重叠、每组一轮且仅 8 个板块延迟样本，不能把这些百分比视为稳定收益。
- 去 Planner 部分结果**无效**：4 个板块规则兜底，另有一处 Critic 调用失败，缺 147 条有效预测。不能用这组低耗时或低 token 与有效组比较。

### 3.2 检索质量、性能及缓存

真实嵌入实验使用同一份 294 篇本地索引。Recall@5 是标注目标进入前五的比例；MRR@5 衡量第一个命中的排名；命中率是至少命中一个目标的查询比例。Fake 用于离线 CI。

| 评测集 | 配置 | Recall@5 | MRR@5 | 命中率 |
|---|---|---:|---:|---:|
| 64 条标题同源查询 | Fake / identity | 0.9688 | 0.927 | 0.969 |
| 64 条标题同源查询 | BGE-M3 / identity | 0.9844 | 0.9505 | 0.9844 |
| 64 条标题同源查询 | BGE-M3 / BGE reranker-base | 0.9844 | 0.9089 | 0.9844 |
| 11 条自然语言查询（同一快照） | Fake / identity | 0.7576 | 0.727 | 0.818 |
| 11 条自然语言查询（同一快照） | BGE-M3 / identity | 0.9394 | 0.864 | 1.000 |

重排原实现可能只看到截断正文，Recall@5/MRR 曾为 0.891/0.596；补上标题后召回恢复，但未超过 identity。64 条无缓存查询中，identity 总 P50/P95 为 **24.055/30.505 ms**，BGE 重排总 P50/P95 为 **110.005/155.266 ms**（其中重排 **80.584/102.459 ms**）。继续默认 identity：没有观察到抵消时延成本的排序收益。按 identity 原始查询平均耗时拆分：嵌入 **20.643 ms**、向量 **4.562 ms**、关键词 **0.457 ms**、RRF **0.021 ms**、identity 重排 **<0.001 ms**。这些是本机检索时间，不是 Agent 时延。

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

**为什么默认只开 L1**：完全重复时 L1 跳过嵌入、检索和重排，热缓存 P95 降约 99.9%，Top 5 不变；100% 命中来自重复重放。L2 命中 20/64（31.25%），仍需嵌入，平均 25.722 ms 对比无缓存 25.573 ms，没有稳定提速，而且 11 条的结果或顺序有变化。Top 5 变化不是误命中的直接证据，也不能据此证明金融语义等价。缓存按板块、日期、配置等隔离，索引写入触发失效，默认进程内 LRU 256 条、TTL 300 秒、L2 阈值 0.97；公司、代码、正负值与否定等边界有离线回归测试。L1 冷组尾时延波动未归因，不把一次记录解释为稳定回归。

### 3.3 RAG 消融、工具输入与真实日报

| 检验 | 已有数据 | 能得出／不能得出的结论 |
|---|---|---|
| Phase 4 `full` / `no-rag`（295 条） | `full` P/R/F1：0.9471/0.9657/0.9563，TP/FP/FN/TN 197/11/7/80；`no-rag`：0.9289/0.9608/0.9446，196/15/8/76 | F1 差 1.17 个百分点，但 `full` Executor 没实际调检索，不能说 RAG 提高了分类 F1。 |
| 创新药（37 条） | Phase 4 `full` F1 0.9667（29/2/0/6），`no-rag` F1 0.9310（27/2/2/6）；Phase 5 标准复测 F1 0.9310，另一次 `no-rag` F1 0.9474（27/1/2/7） | 批次间方向可变，未证实检索改善创新药决策；不能把旧版本的 −0.293 直接与这里相减。 |
| 同一工具结果的输入 token（创新药、真实豆包、5 条检索结果） | 不加观察 **3,948**；原格式 **4,412**（+464）；紧凑格式 **4,230**（+282），少 **182** 输入 token（观察增量 −39.2%） | 隔离的是一个样本的输入格式；不是自动调用频率、额外一轮的完整成本、上下文质量等价或线上收益。 |
| 真实日报完整重放尝试 | 成功 **5/8**（人工智能、储能、创新药、半导体芯片、新能源汽车）；机器人、银行、黄金失败。成功五板块的决策 15 次 / 49,038 token / ¥0.0628，生成 5 次 / 15,686 token / ¥0.0195，合计 **64,724 token / ¥0.0822**，成功板块均价约 ¥0.0164 | 只报告成功子集；**不能外推全日成本**。该五板块端到端 P50/P95 **97.89/118.20 s**，日报生成工具 P50/P95 **17.83/27.90 s**。8 板块尝试共记录 24 次自动补检、0 次缓存命中，不是线上命中率。 |
| 引用结构与正文证据 | Phase 4 40 条补检片段、**33/33** 正文标记可解析、**31/31** 来源匹配；Phase 5 成功日报 **23/23** 标记、**21/21** 来源。离线冒烟 **4/4** 标记、**4/4** 来源。旧日报抽 8 句，助手判 **4 完全支持、4 部分支持、0 完全不支持** | 链接正确不代表论断真实。部分案例把上日变动写成“今日”，或者被引正文不含标题里的数字/推断。8 句不是人工评审，也不估算全量忠实度。 |

### 3.4 验收门禁

| 门禁 | 实测 | 阈值／结论 |
|---|---:|---|
| 本地全量 pytest | **466 通过** | 本文归档时已复跑 |
| 固定快照规则 F1 | **0.8176**（295 条） | ≥0.80、样本 ≥295，通过 |
| 标准真实 Agent F1 | **0.9432**（295 条） | ≥0.90、完整新预测，通过 |
| 精简档相对质量 | **−2.44 pp** | 允许下降 ≤1 pp，未通过 |
| Fake 标题查询 Recall@5 | **0.9688**（64 条） | ≥0.70、样本 ≥50，通过 |
| Fake 自然查询 Recall@5 | **0.7576**（11 条） | ≥0.60、样本 ≥11，通过 |
| 离线引用冒烟 | **4/4 + 4/4** | 缺日报、缺引用或来源不匹配应失败；本次通过 |

[常规 CI](../.github/workflows/ci.yml)做离线测试和引用冒烟，真实 Agent 定期工作流只做决策，避免在每次 PR 调用付费日报。引用冒烟复用了生产检索、日报组装与提取代码，但模型回复由脚本提供。

## 4. 未完成事项与执行顺序

### P0 · 恢复豆包后，补齐必跑项

1. **核验账号及模型**。由账号持有人在供应商侧恢复可调用状态，确认模型仍为同版本、可接受本轮开销。先发一次小请求验证 HTTP 成功和非空 usage；若仍是 `403 AccountOverdueError` 就停止，不重复请求、不绕过计费、不换模型后与旧基线混算。不要记录凭据。
2. **隔离 Planner 的真实贡献**。按下方命令重跑 `no-planner --compact`，用同口径的 `full --compact` 比较才隔离 Planner 变化；再与标准 `full` 对照，判断是否有上线价值。每轮必须覆盖 295/295、无规则兜底、应执行节点没有供应商调用失败。优先顺序是先质量后成本：至少 F1 ≥0.90，且相对同期标准档下降 ≤1 pp；同时看 Precision、Recall、误保留及创新药等板块。精简档自身已经未过门槛，去 Planner 不是默认替换方案；如需再试，可按同样方法做标准提示下的 `full` vs `no-planner`。首轮合格后再交替顺序重复多轮，报告尾时延波动，不用并发/账户故障下的单轮差值作生产承诺。
3. **重跑 8 板块完整日报**。标准档、同一快照、`--dry-run`、**不加** `--decisions-only` 或 `--push`。要求 8/8 有日报、决策与日报均无调用失败/兜底、两类 usage 都可追溯，并验证引用编号与来源。用实际 8 板块调用量计算“单次八板块日报的参考费用”，只有业务明确一天运行一次且计费价格校准后才给出日成本；不含实时抓取、Telegram、基础设施和失败请求可能产生的账单费用。若质量或覆盖不满足则保留完整失败记录，不用子集估算代替验收。

```bash
# 仓库根目录；使用已激活的 Python 环境。真实模型配置事先安全注入。
export RAG_EMBEDDER=bge-m3 RAG_RERANKER=identity RAG_CACHE_MODE=exact RAG_COMPACT_CONTEXT=0
# 已有本地权重时可设：export HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1
# 务必使用新目录：run_agent 会追加 trace，不应混合多轮。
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

CLI 退出 0 不代表上游每个请求成功。复核 trace 的 `agent_fallback`、`llm_call_log`、`digest_llm_call_log` 内的 `ok` 和用量，以及 8 个板块是否都有 `digest`；任何必须调用的节点失败都不能算通过。`compare_runs` 会拒绝覆盖不足，但不能替代逐阶段错误复查。

### P1 · 完成质量与部署证据

| 待办 | 怎么完成、为什么、何时算完成 |
|---|---|
| **引用语义验收** | 从完整真实日报固定种子抽样，用 `citation-audit` 导出标记及片段。人工逐句标记“完全支持 / 部分支持 / 不支持”，检查实体、日期、数字、语气及多个编号的联合证据；如增加 LLM 判定，先用独立人工样本校准一致性，再记录分歧和修正。先防“标题才有数字”“预测写成事实”“昨日写成今日”，修复后在另一次真实输出上复测。验收时分别报告结构和语义结果，不能用 4/4 冒烟替代人工数据。 |
| **真正检验 RAG 的决策价值** | 新增独立样本：标题/摘要不足下判断，但检索正文或历史可解歧；至少覆盖创新药、跨日与金融实体/数字边界。冻结标注与索引后对比 `full` / `no-rag`，记自然工具调用、命中证据与相邻轮输入差，分开报告完全没调工具与实际调工具的案例。可再外加明确要求调工具的受控组，但不要把它当成自然触发率。复用当前 295 条作回归，不继续拿它反复调提示后声称泛化。 |
| **刷新入口自动维护索引** | 若部署要求 UI 自动刷新检索，补上实际运行入口的依赖装配，优先在新闻缓存保存成功后再索引，避免把未持久化结果先写入索引；索引失败应可见、可重建，同时不能破坏主缓存。验证新增可查、重复不重算、更新使旧检索缓存失效、储存或索引失败时回退。现在可用索引 CLI 人工维护。 |
| **证据归档、费用校准及 Git** | 保存各组独立 trace、汇总与样本/代码版本，若日志含新闻正文不得随意提交；配置凭据留在环境变量。用供应商账单实际单价重算，并区分 token 参考价与账单。审查现有已修改及未跟踪文件、离线复跑、人审后再提交（当前没有提交）。 |

### P2 · 有证据后再做，不作为当前发布默认项

- **HNSW、sqlite-vec、pgvector**：原计划中 HNSW 目前未实现，pgvector 本来就是升级项。先收集实际索引规模与向量耗时；只有现有扫描成为服务瓶颈时才用真实语料验证 ANN 的 Recall 损失、构建成本和更新一致性。
- **语义缓存默认开启、查询改写、Critic 直接调工具、板块并发**：都需要单独测量。尤其 L2 必须在代表性查询上评估误用和净延迟，不能用合成 31.25% 或热重放 100% 作为上线理由；并发需对照供应商限流、成本和实际全任务墙钟时间。

## 5. 离线复现与证据位置

```bash
# 不调用付费模型；从仓库根目录执行。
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
# 已有 BGE-M3 权重、本地快照索引及 sentence-transformers 时：
HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1 RAG_RERANKER=identity \
  python -m agent.bench_rag --index data/rag_index.sqlite3
```

- 输入：[候选快照](../data/gold_candidates.jsonl)、[Gold 事实标签](../data/gold_set.jsonl)、[64 条标题检索集](../data/retrieval_eval.jsonl)、[11 条自然语言检索集](../data/retrieval_eval_natural.jsonl)、[引用冒烟夹具](../data/citation_smoke_candidates.jsonl)。快照索引是本地生成物，不是提交物；缺失时以 [README 的建库命令](../README.md#L264-L278)从同一候选快照生成，勿混入历史数据后直接比较。
- 历史原始证据（当前机器已核实文件存在）：[Phase 4 full trace](../.phase4_full_trace.jsonl)、[Phase 4 no-rag trace](../.phase4_norag_trace.jsonl) 为 Git 忽略的本地产物。Phase 5 的 [标准档 trace](</var/folders/49/0gsh696s3_1dbcwtwz5x_nq00000gn/T/stock-phase5.VUA0K5GvR5/baseline.jsonl>)、[精简档 trace](</var/folders/49/0gsh696s3_1dbcwtwz5x_nq00000gn/T/stock-phase5.VUA0K5GvR5/compact.jsonl>)、[日报部分重放 trace](</var/folders/49/0gsh696s3_1dbcwtwz5x_nq00000gn/T/stock-phase5.VUA0K5GvR5/full-digest.jsonl>)及其他实验产物在系统临时目录，可能被清理。[评测报告](EVAL.md#L443-L623)与本页保留可长期阅读的汇总和重跑口径。
- 对外只使用已验证的数据：例如“本地 BGE-M3 在 64 条标题查询中 Recall@5 为 98.44%，在 11 条自然语言查询小样本中为 93.94%；64 条完全重复查询热缓存 P95 由 30.505 ms 降至 0.029 ms，Top 5 不变”。**不要写成线上命中率、完整日报降本，或把未过质量门禁的精简档收益写成已上线结果。**
