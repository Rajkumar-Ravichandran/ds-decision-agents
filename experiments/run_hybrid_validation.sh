#!/usr/bin/env bash
# Out-of-sample check of the hybrid investigation rule (src/dsal/rca/hybrid.py), which was designed
# after seeing scenario_seed=0 results: run the agent and the baseline on a fresh scenario set
# (scenario_seed=10) and score rules, LLM, and hybrid on it. Queued behind other GPU jobs.
set -uo pipefail
cd "$(dirname "$0")/.."

while pgrep -f "run_day3.sh|run_arena.sh|run_followups.sh|analytics eval grid|arena (run|decision-eval)" > /dev/null; do
  sleep 60
done

uv run python - <<'EOF'
import json
from dsal.paths import RUNS_DIR
from dsal.rca.evaluate import run_rca_eval
from dsal.rca.hybrid import evaluate_hybrid

run_rca_eval("rca-baseline-multi-s10", mode="baseline_multi", scenario_seed=10)
run_rca_eval("rca-qwen9b-s10", model="ollama_chat/qwen3.5:9b", scenario_seed=10)
res = evaluate_hybrid(RUNS_DIR / "rca-qwen9b-s10", RUNS_DIR / "rca-baseline-multi-s10", scenario_seed=10)
(RUNS_DIR / "rca-hybrid-s10.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k: v["overall"] for k, v in res.items()}, indent=2))
EOF
