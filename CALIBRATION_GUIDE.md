# Judge Calibration Guide

Calibration ensures that every judge in the panel meets minimum accuracy and bias requirements before scoring evaluation data. The calibration workflow has two phases (judge filtering + prompt comparison) and is invoked through a single command.

## Running Calibration

```bash
# Docker (recommended)
make calibration

# Direct CLI
python -m llm_eval calibrate-full \
  --judges-config configs/judges.yaml \
  --phase1-samples 100 \
  --phase2-samples 50
```

Environment variables (API keys) are read from `.env`.

### Outputs

```
runs/calibration/
  ├── phase1_judges/           # Per-judge metrics from JudgeBench
  ├── phase2_prompts/          # Prompt comparison results
  └── calibration_summary.json # Recommended judges + prompt config
```

Key metrics per judge:

| Metric | Default Threshold |
| --- | --- |
| Accuracy vs. JudgeBench | ≥ 0.60 |
| Abstention rate | < 0.20 |
| Position / length bias | |corr| ≤ 0.30 (informational) |

Judges that fail accuracy or abstention checks are excluded from evaluation runs.

## Configuration

Edit `configs/calibration.yaml` to adjust sampling, concurrency, and thresholds. Important fields:

```yaml
calibration:
  seed: 42
  sample_size: 200            # Optional subsample for faster runs
  max_concurrent: 6           # Parallel LLM calls per process
  judges_config: configs/judges.yaml
  dimensions_config: configs/dimensions_v2_enhanced.yaml
  accuracy_threshold: 0.6
  max_abstention_rate: 0.2
```

Phase 2 uses the same file but swaps prompt configs (V1/V2/V3) automatically.

## Using Calibration Results

- `llm_eval` loads `runs/calibration/judge_profiles.json` during Stage 2 and filters judges that failed calibration.
- To disable filtering (not recommended), set `judging.use_calibration_filter: false` in `configs/run.yaml`.
- The selected prompt configuration is written to `calibration_summary.json` under `phase2_prompt_optimization.recommendations`.

## Troubleshooting

| Issue | Resolution |
| --- | --- |
| All judges fail accuracy | Lower `sample_size` for a quick rerun, adjust `accuracy_threshold`, or provide stronger judges in `configs/judges.yaml`. |
| Frequent API errors | Reduce `max_concurrent` or verify API quotas. |
| No calibration profiles found during evaluation | Re-run `make calibration` before `make e2e-stage2`. |

For a full end-to-end run after calibration, execute `make e2e-all`.

