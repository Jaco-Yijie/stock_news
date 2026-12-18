"""测试公共配置：默认使用 fake 嵌入器，避免测试加载 BGE-M3 真实模型。

安装 sentence-transformers 后，run_agent 的日报自动补检会走默认 bge-m3 嵌入器，
导致测试在无缓存机器上下载模型或长时间加载。测试统一注入 fake；
需要验证真实嵌入的评测脚本请显式传 --embedder bge-m3。
"""
import os

os.environ.setdefault("RAG_EMBEDDER", "fake")
