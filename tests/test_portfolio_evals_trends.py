"""PORTFOLIO_EVALS links recent discover trend integrations."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "PORTFOLIO_EVALS.md"


def test_portfolio_evals_discover_trend_crosswalk() -> None:
    text = DOC.read_text(encoding="utf-8")
    assert "RESOLVELAB" in text or "resolvelab-discover-import" in text
    assert "tracely-discover-import" in text
    assert "evalview-discover-import" in text
    assert "aec-discover-import" in text
    assert "teb-discover-import" in text
    assert "EVALVIEW_DISCOVER_COMPOSE" in text
    assert "**151** trend" in text
    assert "parsebench-discover-import" in text
    assert "strands-eval-discover-import" in text
    assert "roller-bench-discover-import" in text
    assert "assert-eval-discover-import" in text
    assert "waku-gate-discover-import" in text
    assert "hindsight-session-discover-import" in text
    assert "safelabs-eval-discover-import" in text
    assert "clawprobench-discover-import" in text
    assert "waza-discover-import" in text
    assert "kitaru-discover-import" in text
    assert "vercel-agent-eval-discover-import" in text
    assert "****31**" not in text
    assert "TRACE_DISCOVER_COMPOSE" in text
    assert "DISCOVER_COMPOSE_CATALOG" in text
    assert "**4** portfolio" in text
    assert "DISCOVER_SHIP_MANIFEST_INDEX" in text
    assert "ds-abstain-portable" in text
    assert "portfolio_goal_verify.sh" in text
    assert "**161** sketch manifest" in text
    assert "aicgseceval-discover-import" in text
    assert "skillsbench-discover-import" in text
    assert "nemogym-discover-import" in text
    assert "agentenv-discover-import" in text
    assert "clawbench-discover-import" in text
    assert "pandaprobe-discover-import" in text
    assert "traceroot-discover-import" in text
    assert "agentstrace-discover-import" in text
    assert "agentrail-discover-import" in text
    assert "noca-discover-import" in text
    assert "harness2-discover-import" in text
    assert "shannon-discover-import" in text
    assert "websitebench-discover-import" in text
    assert "ifixai-discover-import" in text
    assert "mlebench-discover-import" in text
    assert "verifiers-discover-import" in text
    assert "giskard-discover-import" in text
    assert "futureagi-discover-import" in text
    assert "langfuse-discover-import" in text
    assert "opik-discover-import" in text
    assert "langwatch-discover-import" in text
    assert "phoenix-discover-import" in text
    assert "deepeval-discover-import" in text
    assert "trulens-discover-import" in text
    assert "openlit-discover-import" in text
    assert "mlflow-discover-import" in text
    assert "laminar-discover-import" in text
    assert "helicone-discover-import" in text
    assert "autoevals-discover-import" in text
    assert "langsmith-discover-import" in text
    assert "ragas-discover-import" in text
    assert "promptfoo-discover-import" in text
    assert "judgeval-discover-import" in text
    assert "openllmetry-discover-import" in text
    assert "weave-discover-import" in text
    assert "litellm-discover-import" in text
    assert "cyberplayground-discover-import" in text
    assert "garak-discover-import" in text
    assert "portkey-discover-import" in text
    assert "agenta-discover-import" in text
    assert "evidently-discover-import" in text
    assert "openai-evals-discover-import" in text
    assert "lm-eval-harness-discover-import" in text
    assert "evalscope-discover-import" in text
    assert "routellm-discover-import" in text
    assert "ragaai-catalyst-discover-import" in text
    assert "agno-discover-import" in text
    assert "pydantic-ai-discover-import" in text
    assert "smolagents-discover-import" in text
    assert "browser-use-discover-import" in text
    assert "crewai-discover-import" in text
    assert "langgraph-discover-import" in text
    assert "autogen-discover-import" in text
    assert "llama-index-discover-import" in text
    assert "llamaparse-discover-import" in text
    assert "pathway-discover-import" in text
    assert "docling-discover-import" in text
    assert "mineru-discover-import" in text
    assert "marker-discover-import" in text
    assert "surya-discover-import" in text
    assert "olmocr-discover-import" in text
    assert "paddleocr-discover-import" in text
    assert "nougat-discover-import" in text
    assert "deepseek-ocr-discover-import" in text
    assert "fastmcp-discover-import" in text
    assert "openhands-discover-import" in text
    assert "camel-discover-import" in text
    assert "a2a-discover-import" in text
    assert "adk-discover-import" in text
    assert "mastra-discover-import" in text
    assert "beeai-discover-import" in text
    assert "agentscope-discover-import" in text
    assert "atomic-agents-discover-import" in text
    assert "llm-graph-builder-discover-import" in text
    assert "rag-anything-discover-import" in text
    assert "dspy-discover-import" in text
    assert "instructor-discover-import" in text
    assert "semantic-kernel-discover-import" in text
    assert "mirascope-discover-import" in text
    assert "outlines-discover-import" in text
    assert "guardrails-discover-import" in text
    assert "baml-discover-import" in text
    assert "marvin-discover-import" in text
    assert "sglang-discover-import" in text
    assert "vllm-discover-import" in text
    assert "lmdeploy-discover-import" in text
    assert "haystack-discover-import" in text
    assert "tensorrt-llm-discover-import" in text
    assert "deepspeed-discover-import" in text
    assert "unstructured-discover-import" in text
    assert "chroma-discover-import" in text
    assert "qdrant-discover-import" in text
    assert "lancedb-discover-import" in text
    assert "weaviate-discover-import" in text
    assert "milvus-discover-import" in text
    assert "mem0-discover-import" in text
    assert "zep-discover-import" in text
    assert "letta-discover-import" in text
    assert "cognee-discover-import" in text
    assert "firecrawl-discover-import" in text
    assert "llama-cpp-discover-import" in text
    assert "ollama-discover-import" in text
    assert "jina-reader-discover-import" in text
    assert "scrapegraph-discover-import" in text
    assert "crawl4ai-discover-import" in text
    assert "stagehand-discover-import" in text
    assert "graphiti-discover-import" in text
    assert "lightrag-discover-import" in text
    assert "graphrag-discover-import" in text
    assert "guidance-discover-import" in text
