---
name: ds-decision-analyst
description: Use when a user wants to practice or assess A/B testing, metric root-cause analysis, or causal identification with this repository's deterministic decision-agent simulators. Route the task, keep statistical calculations in code, and separate simulated evidence from real-world decisions.
---

# DS Decision Analyst

Use this project to practice or assess statistical decision workflows. Its scenarios are synthetic. They do not provide evidence about a user's real experiment, metric, or population.

## Select the workflow

- For guided causal practice, run `uv run decide practice-causal --socratic --rounds 5`. Ask one question at a time about assignment, comparison validity, or the target population. Wait for the learner's answer before you give feedback or the next question. Use the answer to choose the next question. If the learner is stuck, give one small hint, then ask again. Do not reveal the case conclusion before the learner has made an attempt. At the end, explain the correct reasoning, identify one remaining limitation, and ask the learner to summarize the lesson.
- For an A/B decision-agent benchmark, run `uv run decide abtest --model rules --name <unique-run-name>`. The rules baseline is deterministic and does not call a model.
- For a metric root-cause benchmark, run `uv run decide rca --baseline --name <unique-run-name>`. This uses the project's deterministic baseline.
- For a causal identification benchmark, run `uv run decide causal --model baseline:design_rules --name <unique-run-name>`. This uses deterministic design rules.
- For an experiment schedule, use `uv run decide abtest-plan --input <portfolio.json>`. Check that the plan has a frozen outcome and guardrails before any outcome analysis.

Use a short, unique run name. Do not overwrite another run. If the user's goal is clear, do not ask them to choose a workflow that the request already identifies.

## Read results carefully

1. Read the saved run summary and relevant result rows. Use `uv run decide report <run-name>` when a Markdown comparison helps.
2. For a completed run that the user wants to preserve, use `uv run decide seal-run --run-dir <run-directory>`, then `uv run decide verify-run --run-dir <run-directory>`.
3. State the simulator, model or baseline, scenario count, score, uncertainty, and main failure modes. Name the run artifact used for each claim.
4. State that the result measures behavior on generated scenarios. Do not describe it as a causal conclusion, shipping recommendation, or performance estimate for the user's real data.

## Model and data boundaries

- Use deterministic baselines by default. Do not start an LLM run or contact a hosted model unless the user asks for it and confirms the configured model is local or approves the remote service.
- Do not pass private or production data into these simulator commands. The commands do not analyze arbitrary user tables as if they were simulator input.
- Never calculate p-values, intervals, power, or treatment effects in prose. Use the repository's tested statistical tools and report their assumptions and limits.
- If the user asks for a real decision, separate the method lesson from the evidence needed for that decision. Ask for the required data and design details; do not use simulator output as a substitute.
