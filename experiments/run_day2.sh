#!/usr/bin/env bash
# Day 2 agent evaluations with the local 9B model, one at a time (the GPU is the bottleneck).
# Waits for any running Day 1 grid to finish first. Resumable: rerun to continue.
set -euo pipefail
cd "$(dirname "$0")/.."

while pgrep -f "dsal eval grid|analytics eval grid" > /dev/null; do sleep 60; done

MODEL=${DSAL_MODEL:-ollama_chat/qwen3.5:9b}
uv run decide abtest --name abtest-qwen9b --model "$MODEL" --seeds 0 --n 45
uv run decide causal --name causal-qwen9b --model "$MODEL" --seeds 0 --n 40
uv run decide rca --name rca-qwen9b --model "$MODEL" --seeds 0 --n 40
