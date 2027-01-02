# Workflow comparison example

This example contains synthetic A/B-agent run records. It does not contain model output and does
not measure an agent. The baseline has 6 correct decisions out of 12 tasks. The candidate has 8.
Both runs share the same simulator truth, task IDs, seed, and source fingerprint.

Run the paired comparison locally:

```bash
uv run decide workflow-compare \
  examples/workflow-comparison-demo/baseline \
  examples/workflow-comparison-demo/candidate \
  --bootstrap-seed 0 \
  --json-out /tmp/workflow-comparison.json \
  --markdown-out /tmp/workflow-comparison.md
```

The command should report a 16.67 percentage-point candidate increase in decision grade and a
zero-point change in workflow completion. Bootstrap intervals describe these 12 synthetic task
clusters only. They are not evidence of model performance.
