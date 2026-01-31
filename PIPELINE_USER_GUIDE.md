# Seven-Stage Evaluation Pipeline – User Guide

This guide explains how to run each stage of the production pipeline with Docker Compose (recommended) or directly via the Python CLI.

## Prerequisites

1. `make setup` – create `.env` and add judge API keys
2. `make download-datasets` – fetch Arena + MT-Bench data
3. `make docker-build` – build the pipeline images

## Stage Summary

| Stage | Make Target / CLI | Output Highlights |
| --- | --- | --- |
| 1. Dataset preparation | `make e2e-stage1` / `python -m llm_eval stage1-prepare` | Arena train/test splits, MT-Bench copy |
| 2. Scoring | `make e2e-stage2` / `python -m llm_eval stage2-score` | Dimension scores + rationales for each model |
| 3. Feature extraction | `make e2e-stage3` / `python -m llm_eval stage3-extract-features` | Δ-dimension feature vectors |
| 4. Weight learning | `make e2e-stage4` / `python -m llm_eval stage4-learn-weights` | Best composite weights + metrics |
| 5. Test evaluation | `make e2e-stage5` / `python -m llm_eval stage5-evaluate-test` | Arena test metrics + bias diagnostics |
| 6. Bias testing | `make e2e-stage6` / `python -m llm_eval stage6-test-bias` | Thresholded bias report |
| 7. MT-Bench validation | `make e2e-stage7` / `python -m llm_eval stage7-full` | Final evaluation on MT-Bench |

`make e2e-all` runs stages 1→7 sequentially.

## Detailed Commands & Tips

### Stage 1 – Dataset Preparation

```
python -m llm_eval stage1-prepare \
  --arena-file data/arena/human_preferences.jsonl \
  --mtbench-file data/mt_bench/human_judgments.jsonl \
  --output-dir runs/e2e_real/prepared \
  --sample-size 100  # optional for dry runs
```

Outputs:
- `arena_train.jsonl` / `arena_test.jsonl`
- `mtbench_human_judgments.jsonl`
- `split_stats.json`

### Stage 2 – Scoring

```
python -m llm_eval stage2-score \
  --train-file runs/e2e_real/prepared/arena_train.jsonl \
  --test-file runs/e2e_real/prepared/arena_test.jsonl \
  --judges-config configs/judges.yaml \
  --dimensions-config configs/dimensions_v2_enhanced.yaml \
  --output-dir runs/e2e_real/scored \
  --sample-size 200 \
  --max-concurrent 8
```

- Executes judge calls concurrently (bounded by `--max-concurrent`)
- Saves `arena_train_scored.jsonl` / `arena_test_scored.jsonl`
- Each score includes mean, standard error, judge count, and rationales

### Stage 3 – Feature Extraction

```
python -m llm_eval stage3-extract-features \
  --train-pairwise runs/e2e_real/prepared/arena_train.jsonl \
  --test-pairwise runs/e2e_real/prepared/arena_test.jsonl \
  --train-scored runs/e2e_real/scored/arena_train_scored.jsonl \
  --test-scored runs/e2e_real/scored/arena_test_scored.jsonl \
  --output-dir runs/e2e_real/features
```

- Produces `arena_train_features.jsonl` / `arena_test_features.jsonl`
- Stores Δ-dimension vectors, rationales, and metadata (length, vendor, etc.)

### Stage 4 – Weight Learning

```
python -m llm_eval stage4-learn-weights \
  --train-features runs/e2e_real/features/arena_train_features.jsonl \
  --val-features runs/e2e_real/features/arena_test_features.jsonl \
  --methods equal,pca,logistic \
  --output-file runs/e2e_real/artifacts/weights.json \
  --fairness-threshold 0.05 \
  --stability-threshold 0.10
```

- Evaluates each method on validation data
- Applies hierarchical tie-breaker: AUC → F1 → Accuracy → Brier
- Fails fast if fairness/stability gates are not met

### Stage 5 – Test Evaluation

```
python -m llm_eval stage5-evaluate-test \
  --test-features runs/e2e_real/features/arena_test_features.jsonl \
  --weights-file runs/e2e_real/artifacts/weights.json \
  --output-file runs/e2e_real/artifacts/test_evaluation.json
```

- Computes metrics (AUC, Brier, Accuracy, F1)
- Aggregates dimension contributions and bias diagnostics
- Stores representative samples with judge rationales for debug

### Stage 6 – Bias Testing

```
python -m llm_eval stage6-test-bias \
  --test-evaluation runs/e2e_real/artifacts/test_evaluation.json \
  --bias-threshold 0.05
```

- Reports pass/fail for `length_corr`, `position_corr`, `self_vendor_bias`
- Threshold can be adjusted per compliance requirements

### Stage 7 – MT-Bench Validation

```
python -m llm_eval stage7-full \
  --mtbench-file data/mt_bench/human_judgments.jsonl \
  --judges-config configs/judges.yaml \
  --dimensions-config configs/dimensions_v2_enhanced.yaml \
  --weights-file runs/e2e_real/artifacts/weights.json \
  --output-dir runs/e2e_real \
  --sample-size 80 \
  --max-concurrent 8
```

- Scores MT-Bench once (no train/test split) and extracts features
- Evaluates with frozen weights and saves `mtbench_evaluation.json`

## Concurrency & Cost Control

- All scoring commands accept `--sample-size` to reduce total prompts
- Calibration config (`configs/calibration.yaml`) and run config (`configs/run.yaml`) expose `max_concurrent` defaults
- Use smaller values (e.g., 2–4) when rate limits are tight

## Dashboard

After `make e2e-all`, run `make dashboard-up` and browse `http://localhost:8080`. The HTML report contains:

- Judge calibration summaries
- Dimension heatmaps and rankings
- Bias diagnostics and sample rationales

Stop the service with `make dashboard-down`.

## Troubleshooting

- Missing credentials → confirm `.env` contains required API keys
- Rate limit / quota errors → reduce `--max-concurrent` or `--sample-size`
- Empty MT-Bench features → ensure Stage 7 scored file path exists (`mtbench_scored.jsonl`)

For deeper diagnostics inspect `runs/<timestamp>/` and container logs (`make docker-logs`).

