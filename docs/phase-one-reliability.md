# 第一阶段工程验证

以本地 main 的 98d49d4 为基础，保留工作区已有评测实验。复盘提及的 54257b2 未出现在本地或本次获取的 origin/main 中。此处只记录实际验证的变更，未复现新版模型效果。

## 变更与故障行为

| 范围 | 文件 | 行为 |
|---|---|---|
| 规则与复核 | classifier.py、fetcher.py、tools/classify.py | 以命中规则的最低分和风险类型计算支持度。普通词达到门槛不再全部复核。高风险类别、泛词和短缩写保留额外检查。失败保留待复核，真实拒绝仍剔除，失败结果不进模型缓存。 |
| 配置 | config_store.py、sectors.py、data/events_config.json、tools/fetch.py、tools/schemas.py | 常规任务复用当次板块配置，快照重放使用本地配置。默认油价能源映射移除不存在的石油石化。外部自定义配置仅报告无效引用。 |
| 数据 | news_store.py、supabase_store.py、tools/dedupe.py | 链接按新闻类型、板块和事件类别区分。外部事件分类别去重。主键字段无竖线时沿用旧 ID，有竖线时用无歧义编码。基于旧快照更新时先写入新键，成功后再清理旧键。 |
| 刷新 | refresh.py、refresh_job.py、main.py | 同一进程采集请求最多 8 路。增量任务按实际出错组数判断全失败，保留缓存、停止推送、命令退出 1。成功空结果和部分失败单独处理。 |
| 通知 | notify.py、.gitignore | 按通道记录成功指纹。旧无前缀指纹继续生效。同日相同链接序列的早报仅重试未成功通道。本地同目录临时文件写入后原子替换，历史损坏时停止推送。 |
| Agent | agent/graph.py、agent/run_agent.py | 兼容 1 至 3 个 Planner 主题。记录候选去向、截断和推送状态。空摘要不发送，纯规则档跳过摘要和推送。 |

## 本地复验

在项目根目录运行。重放命令使用临时目录，避免覆盖已有 trace。

```sh
.venv/bin/python -B -m pytest -q
trace_dir=$(mktemp -d)
.venv/bin/python -B -m agent.run_agent --pipeline rules --replay data/gold_candidates.jsonl --dry-run --compare --trace-out "$trace_dir/replay.jsonl"
git diff --check
```

- 8 个板块共 295 条候选，纯规则保留 295，排序截断 215，最终 80。每个板块核对 classified = kept + truncated 及 after_dedupe = dispositions 长度。候选已预筛，这些数量不能证明分类精度。
- refresh_job 的可选参数 --trace-filters 将过滤阶段、原因及新闻指纹写到本地标准错误。该参数不会禁用实际抓取或写缓存。常规刷新计数中的 fetched 是来源清洗和板块内过滤后的数量。Agent 和定时刷新是两条独立执行路径，计数不应直接相加。
- 重点回归见 tests/test_phase_one.py、tests/test_agent.py、tests/test_dashboard_security.py、tests/test_review_fixes.py、tests/test_tools.py、test_classifier.py。工作区另有未跟踪的 tests/test_effectiveness.py 和 tests/test_pilot_preparation.py，已适配模型参数和 AppTest 路径。

## 上线前

先备份真实缓存，在隔离库验证含竖线的旧行迁移。已因旧主键碰撞丢失的数据需从原始来源恢复。规则支持度是启发式分数，需在独立标注集复测误报与漏报。待复核项会在后续经过相同过滤时再尝试，没有后台人工队列。

本地锁在 POSIX 系统覆盖使用同一数据目录的进程。不同机器同时刷新 Supabase 仍可能相互覆盖，部署时应保证单写者。发送后、历史保存前崩溃，或者单通道分段发送中途失败，仍可能重复发送。旧历史缺乏通道信息，无法自动还原过去漏发的消息。未对真实 Supabase、外部新闻源、付费模型或通知渠道执行线上验证。
