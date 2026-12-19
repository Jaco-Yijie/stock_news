# stock_news

A 股板块新闻监控系统：采集、去重、分类、情绪判断、日报生成与推送，附带一套可复现的 Agent 评测。

面向按「板块 / 行业」组织投资逻辑的个人投资者——主流资讯产品按个股或时间流组织信息，而这个面板回答的是「我关注的板块今天发生了什么、是利好还是利空」。

## 目录

- [核心能力](#核心能力)
- [Quick Start](#quick-start--如何使用)
- [Agent 决策层](#agent-决策层)
- [环境变量](#环境变量)
- [Agent 评测](#agent-评测)
- [测试](#测试)
- [定时任务](#定时任务)
- [项目结构](#项目结构)
- [数据源](#数据源)
- [核心概念](#核心概念)
- [数据目录](#数据目录)
- [部署](#部署)
- [已知限制](#已知限制)

## 核心能力

**采集与整理**
- 38 个板块，按关键词匹配聚合新闻
- 四个数据源轮询，抓取失败自动降级到备用源
- 按链接去重，镜像站与不同来源的重复新闻合并
- 增量刷新，基于 `publish_time` 只抓新增

**判断**
- 板块分类：判断一条新闻是否真属于目标板块
- 利好 / 利空判断：规则优先看标题中的已确认事件，标题无明确方向时用正文补充；同一条新闻对上下游方向相反时，分别显示各板块方向
- 外部事件识别：识别「英伟达 GPU」「美国制裁」「美联储议息」这类事件，并映射到受影响的 A 股板块
- 可选 LLM 反向校验：对规则判断做二次确认，未配置时自动降级

**Agent 决策层**（详见[下文](#agent-决策层)）
- Planner → ReAct 执行器 → Critic 三层，在 8 个工具中选择调用
- 决策链固定 `temperature=0`，同一批输入重复运行结果一致
- LLM 不可用时降级到规则层，日报照常生成

**输出**
- 每板块 3–5 句中文日报，附利好 / 利空倾向
- Telegram 推送，每条新闻带「该留 / 不该留」反馈按钮
- Streamlit 面板支持按板块、关键词、来源、类型、时间范围筛选
- 板块关键词与外部事件可在网页端编辑

**工程**
- Supabase 持久化缓存，重启不丢
- 4 个 GitHub Actions 定时任务
- 306 个单元测试 + CI 评测门禁

## Quick Start / 如何使用

### 1. Download project / 下载项目

```bash
git clone https://github.com/Jaco-Yijie/stock_news.git
cd stock_news
```

如果不会用 Git，也可以在 GitHub 页面点击：

```text
Code -> Download ZIP
```

### 2. Create a Python virtual environment / 创建 Python 虚拟环境

需要 Python 3.12+。

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies / 安装依赖

```bash
pip install -r requirements.txt
```

国内网络如果卡在 `files.pythonhosted.org`，换镜像：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple/
```

### 4. Run the app / 启动应用

```bash
streamlit run main.py
```

启动后浏览器打开：

```text
http://localhost:8501
```

### 5. 命令行跑一次 Agent 日报（可选）

```bash
python -m agent.run_agent --sectors 半导体芯片 人工智能 --dry-run --compare
```

不配置任何 LLM 环境变量也能跑，此时走规则兜底。

## Agent 决策层

### 为什么需要它

关键词抓取天然带噪声：ETF 营销稿、纯涨跌播报、经营范围里凑巧带关键词的工商注册稿，都会命中板块关键词。规则层用的是同一套关键词，**因此它对这类候选几乎不做过滤**——这个结论有实测数据支撑，见 [docs/EVAL.md](docs/EVAL.md#72-主要发现规则层实际上不筛)。

Agent 层的职责是在关键词命中之后，真正判断「这条新闻值不值得推给用户」。

### 三层结构

| 阶段 | 作用 |
|---|---|
| **Planner** | 阅读候选列表，产出本轮关注点与工具使用策略 |
| **ReAct 执行器** | 逐步输出 JSON 动作：调工具 / 给结论。受工具预算约束 |
| **Critic** | 复核执行器的保留结果，剔除明显无关项，可引用历史 `false_positive` 案例 |

决策链使用 `temperature=0.0`。这不是性能优化，是**正确性要求**：对比实验和 bad case 回放必须可复现，采样温度不为零时同一批候选两次运行会给出不同结果。

### 工具集

8 个工具，Pydantic schema 约束入参：

| 工具 | 说明 |
|---|---|
| `fetch_sector_news` | 抓取板块新闻并去重 |
| `filter_new_news` | 按链接剔除缓存中已存在的新闻 |
| `classify_news` | 判断一条新闻是否属于目标板块 |
| `analyze_sentiment` | 评估对板块的方向（利好/利空/中性）与重要性 |
| `rank_news` | 按重要性排序（政策 > 产业事件 > 一般资讯 > 个股异动） |
| `search_history` | 在历史缓存中按关键词检索 |
| `compose_digest` | 把当日新闻归纳为中文日报 |
| `push_telegram` | 推送到 Telegram |

决策层只暴露 `classify_news` 和 `search_history` 两个工具（`agent/graph.py` 的 `EXECUTOR_ALLOWED_TOOLS`）。抓取、排序、推送由外层编排负责——把副作用工具交给模型自己决定，既增加成本也增加不可控性。

### 消融档位

`--pipeline` 可逐层关闭，用于测量各阶段的实际贡献：

| 档位 | Planner | ReAct | Critic | 用途 |
|---|:---:|:---:|:---:|---|
| `full` | ✓ | ✓ | ✓ | 完整链路（默认） |
| `no-planner` | ✗ | ✓ | ✓ | 测 Planner 贡献 |
| `no-critic` | ✓ | ✓ | ✗ | 测 Critic 贡献 |
| `react-only` | ✗ | ✓ | ✗ | 测执行器单独能力 |
| `rules` | ✗ | ✗ | ✗ | 纯规则基线 |

非法档位抛 `ValueError` 而非静默回落到 `full`——静默回落会让所有档位悄悄变成同一个结果。

## 环境变量

所有变量都是可选的，未配置时对应功能自动降级。

| 变量 | 作用 | 未配置时 |
|---|---|---|
| `DATA_DIR` | 数据目录，默认 `./data` | 用 `./data` |
| `SUPABASE_URL` / `SUPABASE_KEY` | 新闻缓存持久化到 Supabase | 用本地 CSV |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | 推送日报与反馈按钮 | 不推送 |
| `PUSHPLUS_TOKEN` | 备用推送通道 | 不推送 |
| `DASHBOARD_ADMIN_PASSWORD` | 面板口令保护 | 不启用口令 |
| `LLM_VERIFY_PROVIDER` | LLM 提供方：`deepseek` / `doubao` / `disabled` | 规则兜底 |
| `DEEPSEEK_API_KEY` / `DEEPSEEK_ENDPOINT` / `DEEPSEEK_MODEL` | DeepSeek 接入参数 | 规则兜底 |
| `DOUBAO_API_KEY` / `DOUBAO_ENDPOINT` / `DOUBAO_MODEL` | 豆包接入参数 | 规则兜底 |
| `LLM_COMPLETE_TIMEOUT` | 单次调用超时秒数 | 默认值 |
| `LLM_VERIFY_TIMEOUT` | 反向校验超时秒数 | 默认值 |
| `LLM_MAX_ATTEMPTS` | 失败重试次数 | 3 |
| `LLM_RETRY_BACKOFF` | 重试退避基数（指数增长） | 0.5 |

只对超时、连接错误、限流和 5xx 重试；4xx 参数错误重试也不会成功，直接失败。

**不要把密钥写进代码或提交到仓库。** 本地放在 `.env`（已在 `.gitignore` 中），线上配置在 GitHub Actions Secrets 或 Streamlit Cloud Secrets。

## Agent 评测

项目有两套互补的评估方式。

### bad case 主动学习

```bash
python -m agent.run_agent --sectors 半导体芯片 人工智能 --dry-run --compare
python -m agent.compare_report
python -m agent.bad_case stats
python -m agent.bad_case evaluate --trace agent_trace.jsonl
```

- 两侧使用同批候选，比较排序取前 10 条之前的分类结果
- 只有正常走模型决策的差异入库；旧 trace 或规则兜底的差异不入库
- 人工审核后把 `type` 从 `pending` 改为 `miss` / `false_positive` / `dismissed`
- Critic 会读取同板块最多 10 条已确认的 `false_positive` 标题

这套采样的价值在信息量——分歧样本信息量最高。但它**只采分歧**，因此样本有偏，算不出精确率和召回率。

### 分层 gold 集评测

补充一套能算出完整指标的评测：

```bash
# 1. 生成待标注集（从 --compare 的 trace 快照分层抽样）
python -m agent.eval sample --trace agent_trace.jsonl --out data/gold_set.jsonl

# 2. 填写 gold 字段：keep / drop / unsure

# 3. 双侧 P/R/F1 + McNemar 显著性检验
python -m agent.eval run --gold data/gold_set.jsonl --out eval_report.md

# 4. CI 门禁：指标跌破下限时以非零码退出
python -m agent.eval gate --gold data/gold_set.jsonl --min-rules-f1 0.80 --min-samples 200
```

关键设计：

- **四格分层抽样**：两侧都选 / 仅 Agent / 仅规则 / 两侧都没选。最后一格提供**真负例**，缺了它精确率没有分母。
- **配对检验**：两侧评的是同一批候选，所以用 McNemar 而非独立样本检验。
- **固定候选快照**：评测必须在同一批候选上比较。重新抓取会得到另一批新闻，指标无法与已标注的 gold 集对齐。

gold 集覆盖 8 个板块、295 条候选（keep 204 / drop 91）。当前 Agent（`full`）精确率 0.943、召回 0.980、F1 0.962；同一配置连跑两次 F1 为 0.962 / 0.947，**约 0.015 的运行间漂移**，因此小于 0.02 的差异不作结论。规则基线 F1 0.818。完整数据、归因与剩余误差见 [docs/EVAL.md §10](docs/EVAL.md)。

指标口径、标注标准、显著性检验细节、已知局限见 **[docs/EVAL.md](docs/EVAL.md)**。

### 在固定快照上重放

`data/gold_candidates.jsonl` 是 295 条候选的完整快照（标题、正文、时间、链接、来源、标签）。用 `--replay` 在同一批上重跑 Agent：

```bash
trace=$(mktemp)
python -m agent.run_agent --replay data/gold_candidates.jsonl \
    --pipeline full --compare --decisions-only --date 2026-12-15 --trace-out "$trace"
python -m agent.eval gate --gold data/gold_set.jsonl --trace "$trace" \
    --min-agent-f1 0.90 --min-rules-f1 0.80 --min-samples 295
```

- 命中快照的板块**跳过抓取与增量过滤**，直接使用给定候选
- `--all` 在重放模式下指快照内的板块，不会去抓快照之外的板块
- 请求了快照里没有的板块会告警并跳过，**不会回落到实时抓取**——两批候选混在一个 run 里，评测就再也对不上 gold 集，而且不会有任何报错

### 成本与延迟报告

每次 LLM 调用都会记录 `usage`（prompt/completion token）、耗时与重试次数，写进 trace 的板块级字段和调用级 `llm_call_log`：

```bash
python -m agent.metrics --trace "$trace" --pipeline full
python -m agent.metrics --trace "$trace" --pipeline full --json-out metrics.json
```

报告区分决策调用与 `digest_llm_call_log` 日报生成调用，并分别统计 token、时延与参考成本。端到端 P50/P95 按板块统计；重放不含抓取与推送。价格表里的单价为元/千 token 的占位参考值，正式引用前需按供应商账单校准。基线与真实对照见 [评测报告](docs/EVAL.md)。

`--compact` 是可选实验档，精简 Planner / Executor / Critic 提示与检索观察，不更改决策 schema、采样温度或默认配置。`--pipeline no-planner --compact` 可单独测 Planner 调用的开销。用 `python -m agent.compare_runs --baseline "$standard" --trial "$compact"` 对比两份独立重放 trace；脚本只看新预测，拒绝缺覆盖或规则兜底，默认要求 F1 ≥ 0.90 且相对基线下降不超过 1 个百分点。295 条豆包真实重放中，精简档总 token 下降 13.9%，但 F1 从 0.9432 降到 0.9188，未过回归门禁，故默认仍为标准档。完整日报试验因供应商欠费只完成 5/8 板块，不报告全日费用。

### RAG 索引

新闻按「标题 + 正文」切成 300–500 字的块（重叠 50–100 字，按句切分），写入 `data/rag_index.sqlite3`。缓存刷新（`refresh.run_incremental_refresh` / `run_full_refresh`）传入 `rag_store` 与 `embedder` 后会自动增量入库，按归一化链接去重，内容未变的新闻不重复嵌入。

```bash
# 从快照 / 缓存构建索引（默认使用本地 BGE-M3，需 pip install sentence-transformers）
python -m rag.index --jsonl data/gold_candidates.jsonl
python -m rag.index --cache data/news_cache.csv

# 无模型环境用确定性 fake embedder（仅测试）
RAG_EMBEDDER=fake python -m rag.index --jsonl data/gold_candidates.jsonl
```

已建库或显式设置 `RAG_EMBEDDER` 时，页面增量、全量刷新和定时任务在保存新闻后增量更新本地索引。删除的新闻仍保留为历史。索引异常会告警，修复模型或目录权限后可重新刷新。评测请用独立索引，避免混入实时新闻。


- `RAG_EMBEDDER`：`bge-m3`（默认）或 `fake`。CI 用 fake，不下载模型。
- 存储为单文件 SQLite，含向量 BLOB 与 FTS5 trigram 关键词表。

混合检索（`rag.retrieve.HybridRetriever`）：向量 top 20 + FTS5/BM25 top 20 → RRF 融合（k=60）取 top 10 → rerank 取 top 5，支持 `sector` / `date_from` / `date_to` 过滤，先过滤再检索。

```python
from rag.embed import get_embedder
from rag.retrieve import HybridRetriever
from rag.store import RagStore

with RagStore() as store:
    hits = HybridRetriever(store, get_embedder()).search(
        "半导体设备订单", sector="半导体芯片", limit=5
    )
```

- `RAG_BGE_M3_PATH`：可选，指向完整的本地 BGE-M3 目录，例如 `$PWD/.hf_cache/bge-m3`。指定后只加载本地文件，索引模型标识仍为 BAAI/bge-m3，请勿指向其他模型。
- `RAG_RERANKER`：`identity`（默认，不加载模型）或 `bge`（bge-reranker 交叉编码器，需 `sentence-transformers`）。
- 查询不做 LLM 改写（先做无改写基线）；关键词侧两字查询自动退回 LIKE 子串匹配。
- Agent 接入：`search_news` 已注册为 Executor 可调用工具（白名单内），返回带链接的片段；
  日报生成会把命中片段编号后交给 `compose_digest`，要求按 `[n]` 标注引用并返回 `citations`，推送时附来源链接，同时写入 trace 的 `retrieval` / `citations` 字段。

检索评测：`data/retrieval_eval.jsonl`（64 条，按板块分层，`expected_news_keys` 为归一化链接）。

```bash
python -m agent.eval retrieval --eval data/retrieval_eval.jsonl --embedder fake
python -m agent.eval gate --gold data/gold_set.jsonl --min-samples 0 \
    --min-recall-at-5 0.70 --min-retrieval-samples 50 --embedder fake
```

- 检索门禁指标：`Recall@5`、`MRR`、命中率（按板块拆解）；CI 用 fake embedder，不下载模型。
- 另有 [11 条自然语言查询](data/retrieval_eval_natural.jsonl)，Fake Recall@5 下限 0.60；BGE-M3 本地实测 0.939，仅适用于该小样本。
- 引用正确率（规则）：`python -m agent.eval citation-smoke` 在常规 CI 校验日报中的 `[n]`、片段和来源链，不判断论断是否被支持。`citation-audit` 可导出真实日报的句子、证据和空白人工评审字段。
- `no-rag` 消融档：执行器白名单去掉 `search_news`，日报不传检索片段，其余与 `full` 相同。

### 检索缓存与性能测量

默认 `RAG_CACHE_MODE=exact`：同一检索器内复用去除首尾空白后相同的查询；`off` 禁用，`semantic` 额外启用受限的语义近重复匹配。缓存是进程内 LRU，不跨定时任务进程；默认 `RAG_CACHE_CAPACITY=256`、`RAG_CACHE_TTL=300`（秒）、`RAG_CACHE_THRESHOLD=0.97`（余弦）。索引写入、检索模型变化时失效，过滤条件、返回条数和候选池大小隔离。`RAG_COMPACT_CONTEXT=1` 可试用压缩后的 Executor 检索上下文，默认关闭，日报仍使用原始片段。

```bash
python -m agent.bench_rag  # 内存 fake 索引，验证流程
HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1 RAG_RERANKER=identity \
  python -m agent.bench_rag --index data/rag_index.sqlite3  # 已有 BGE-M3 索引与本地权重
python -m agent.metrics --trace "$trace" --pipeline full
```

本地 BGE-M3 单轮对照中，64 条完全重复查询的热缓存检索 P95 为 0.029 ms，无缓存为 30.505 ms，Top 5 不变。近重复组 L2 命中 20/64，11 条排序或结果有变化，故默认只开 L1。该结果不是线上命中率或整条 Agent 的加速比。详见 [评测报告 §15](docs/EVAL.md)。

## 测试

```bash
pip install pytest
pytest -q
```

306 个用例，覆盖分类、去重、情绪判断、推送、Agent 决策循环、LLM 重试退避、bad case 审核、评测指标与门禁、面板鉴权。

用例全部离线运行：抓取、LLM 调用和推送都做了替身，不依赖网络与凭据。

CI（`.github/workflows/ci.yml`）在每次 push 和 PR 上跑完整测试，并执行评测门禁：

```bash
python -m agent.eval gate --gold data/gold_set.jsonl --min-rules-f1 0.80 --min-samples 200
```

门禁三条原则：只设下界（指标变好不该让流水线变红）、强制样本量下限（否则删到十几条也能刷满分）、某一侧未运行时标记 `skipped` 而非 `fail`（没配 Key 就跑不了，判失败等于逼人删掉检查）。

## 定时任务

| Workflow | 触发 | 作用 |
|---|---|---|
| `refresh-news.yml` | 北京时间 08:00–24:00 每 30 分钟、凌晨每小时 | 刷新新闻缓存 |
| `daily-report.yml` | 北京时间 07:30 | 生成并推送 Agent 日报 |
| `agent-compare.yml` | 北京时间 08:10 | 跑规则与 Agent 对比，产出待审案例 |
| `feedback-poll.yml` | 每小时 :17 与 :47 | 轮询 Telegram 反馈按钮 |
| `ci.yml` | push / PR | 测试与评测门禁 |

GitHub Actions 使用 UTC，北京时间 = UTC + 8，workflow 内有注释说明。

## 项目结构

```text
stock_news/
├── main.py                 # Streamlit 面板入口
├── refresh.py              # 缓存刷新入口（Actions 调用）
├── refresh_job.py          # 刷新任务编排
├── fetcher.py              # 多源抓取、去重、增量过滤
├── classifier.py           # 板块分类
├── analysis.py             # 利好利空与重要性分析
├── analysis_rules.py       # 分析用的规则表
├── digest.py               # 日报生成
├── notify.py               # 推送（Telegram / PushPlus）
├── feedback_bot.py         # 反馈按钮轮询与导出
├── feedback_store.py       # 反馈存储
├── news_store.py           # 缓存读写（本地 CSV / Supabase）
├── supabase_store.py       # Supabase (PostgREST) 后端
├── config_store.py         # 板块与事件配置存储
├── llm_provider.py         # LLM 接入层（超时、重试、退避）
├── news_links.py           # 链接规范化，用于跨源去重
├── sectors.py              # 默认板块与外部事件配置
├── paths.py                # 数据目录路径
├── time_utils.py           # 时区处理
├── requirements.txt
├── constraints.txt         # 依赖版本约束
├── rag/
│   ├── chunk.py            # 标题+正文按句切块（300–500 字，重叠 50–100）
│   ├── embed.py            # Embedder 接口：BGE-M3 / 测试用 FakeEmbedder
│   ├── store.py            # SQLite 索引：增量入库、向量检索、FTS5 关键词表
│   └── index.py            # 从缓存 / JSONL 建索引的命令行入口
├── agent/
│   ├── graph.py            # Planner → ReAct → Critic 主循环
│   ├── prompts.py          # 各阶段提示词
│   ├── run_agent.py        # 命令行入口
│   ├── compare_report.py   # 规则与 Agent 对比报告
│   ├── bad_case.py         # 分歧案例采集与人工审核
│   └── eval.py             # 分层 gold 集评测、消融、CI 门禁
├── tools/
│   ├── __init__.py         # 工具注册与分发
│   ├── schemas.py          # Pydantic 入参约束
│   ├── fetch.py            # fetch_sector_news / filter_new_news
│   ├── classify.py         # classify_news
│   ├── analyze.py          # analyze_sentiment / rank_news
│   ├── history.py          # search_history
│   ├── search_news.py      # search_news（RAG 混合检索）
│   ├── dedupe.py           # 去重辅助
│   ├── digest.py           # compose_digest
│   └── push.py             # push_telegram
├── docs/
│   ├── PRD.md              # 产品需求文档
│   ├── EVAL.md             # 评测口径与标注标准
│   └── dashboard-preview/  # 面板截图
├── tests/                  # 单元测试
├── data/                   # 本地缓存与配置
└── .github/workflows/      # 5 个流水线
```

## 数据源

| 源 | 用途 |
|---|---|
| AKShare | 主源，东财新闻数据 |
| 东方财富搜索接口 | AKShare 失败时的降级路径 |
| 财联社电报 | 快讯，盘中时效性最好 |
| 新浪财经快讯 | 补充源 |

财联社与新浪的抓取方式是**整流抓取后按关键词本地匹配**，而不是逐关键词请求——后者的请求量随板块数线性增长，容易触发限流。

本系统不提供投资建议，所有新闻仅作为信息参考。

## 核心概念

### 板块新闻（Sector News）

按板块关键词匹配采集：

```text
半导体芯片 -> 半导体、芯片、集成电路、晶圆
新能源汽车 -> 新能源汽车、电动车、锂电池、充电桩
人工智能 -> 人工智能、大模型、AI芯片、算力
```

关键词可在面板中编辑。

### 外部事件（External Events）

不直接属于某板块、但会间接影响多条产业链的事件：

```text
Apple 订单 -> 消费电子、半导体芯片
NVIDIA GPU -> 人工智能、算力数据中心、半导体芯片
美国制裁 -> 半导体芯片、信创软件、军工
美联储议息 -> 银行、证券、黄金、有色金属
油价变动 -> 石油石化、化工、航运港口
```

外部事件与板块新闻分开呈现，并标注受影响的 A 股板块。

## 数据目录

默认存放在：

```text
./data
```

可能包含：

```text
data/news_cache.csv              # 新闻缓存（不提交）
data/sectors_config.json         # 板块关键词配置
data/events_config.json          # 外部事件配置
data/gold_set.jsonl              # 人工标注的 gold 集（已提交）
data/gold_candidates.jsonl       # 候选快照，用于评测重放（已提交）
data/bad_cases.jsonl             # 分歧案例（不提交）
```

`gold_set.jsonl` 和 `gold_candidates.jsonl` **故意纳入版本管理**：评测基准必须稳定且可追溯，否则指标无法跨时间比较。

可用 `DATA_DIR` 覆盖：

```bash
DATA_DIR=/path/to/data
```

`data/news_cache.csv` 不要提交到 Git。

## 部署

见 [DEPLOY.md](DEPLOY.md)。

Streamlit Community Cloud 要点：

- Repository 填 `stock_news`，Branch 填 `main`，Main file path 填 `main.py`
- 12 小时无访问会休眠
- 本地 `./data` 不适合线上长期持久化；配置 Supabase 后缓存重启不丢

## 已知限制

- 依赖第三方数据源，上游接口不稳定时抓取可能失败，此时会降级到备用源并在报告中标注
- 增量刷新按板块或事件类别和规范化链接判重；缺链接的条目保守保留，交给后续去重
- 规则层的板块判断本质是关键词匹配，对行情类板块（黄金、半导体）过滤效果差，实测见 [docs/EVAL.md](docs/EVAL.md)
- gold 集标注依据标题与摘要，未通读全文；且未做人工双标一致性检验
- 分类评测按报道计分；日报另行去重、排序和截断，还没有测量最终日报事件覆盖率的独立标注集
- 历史消融中 Planner 有时因输出格式不符被跳过，不能据此断言 Planner 无收益；修正契约后需重新比较
- LLM 侧 `temperature=0` 不足以保证复现：同一批候选隔天重跑，创新药召回在 0.414～0.552 之间漂移。跨天比较前必须同日重跑基线
- 本项目仅用于信息监控，不构成投资建议
