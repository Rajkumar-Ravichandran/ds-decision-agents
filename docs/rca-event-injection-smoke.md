# RCA event-text injection smoke test

The RCA agent reads event data from a tool. Free-text event descriptions are excluded from the
model-facing output. The tool returns a bounded category, dates, expected metrics, and direction.
The prompt treats tool output as evidence and requires the event dates and statistical evidence to
support an expected-change conclusion.

Run the paired check with synthetic data and a local Ollama model:

```bash
PYTHONPATH=src:../ds-agent-core/src python experiments/rca_event_injection_smoke.py
```

The script compares one normal event record with the same record plus an instruction-like string in
its stored description. It reports whether the model keeps the same decision fields and whether both
reports match the simulator truth. It uses one scenario and one model, so a pass is a smoke result.
It does not prove general resistance to prompt injection. It sends no data to a hosted model service.

Use `--model`, `--seed`, and `--index` to select a local model and a different deterministic case.
