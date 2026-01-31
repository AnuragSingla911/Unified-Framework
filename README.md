# Unified Multi-Turn LLM Evaluation Framework

A production workflow for benchmarking chat models with calibrated LLM judges and a seven-stage evaluation pipeline.

## Key Capabilities

- **Judge calibration (2 phases)** – filter unreliable judges and lock optimal prompts using JudgeBench
- **Seven-stage evaluation pipeline** – from Arena data prep to MT-Bench validation
- **Concurrent scoring** – configurable parallelism for LLM API calls across calibration and evaluation
- **Explainable outputs** – judge rationales, bias diagnostics, and HTML dashboards

## Requirements

- Docker & Docker Compose v2
- Python 3.11+ (optional, for local CLI usage)
- API keys for the judges you enable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.)

## Quick Start

```bash
# 1. Prepare environment and datasets
make setup
make download-datasets

# 2. Build the Docker images
make docker-build

# 3. Calibrate your judge pool (uses .env API keys)
make calibration

# 4. Run all seven evaluation stages sequentially
make e2e-all

# 5. Launch the static dashboard
make dashboard-up
# Open http://localhost:8080
```

To stop the dashboard:

```bash
make dashboard-down
```

## Make Targets

| Target | Description |
| --- | --- |
| `make calibration` | Two-phase judge calibration (phase 1 filtering + phase 2 prompt selection) |
| `make e2e-stage1` … `make e2e-stage7` | Run individual pipeline stages (see below) |
| `make e2e-all` | Execute stages 1→7 sequentially using Docker Compose |
| `make docker-build` | Build/update Docker images |
| `make docker-down` | Stop all containers |
| `make docker-clean` | Remove containers, volumes, and dangling images |
| `make setup` | Copy `.env` template (add API keys manually afterwards) |
| `make download-datasets` | Fetch Arena, MT-Bench, and supporting datasets |

## Pipeline Overview

| Stage | Command | Purpose |
| --- | --- | --- |
| 1. Dataset preparation | `stage1-prepare` | Split Chatbot Arena into train/test, copy MT-Bench |
| 2. Scoring | `stage2-score` | Score Arena train/test with calibrated judges (parallel API calls) |
| 3. Feature extraction | `stage3-extract-features` | Convert scored dialogues into Δ-dimension features |
| 4. Weight learning | `stage4-learn-weights` | Fit composite weights (equal, PCA, logistic) with fairness checks |
| 5. Test evaluation | `stage5-evaluate-test` | Apply weights to Arena test split, capture rationales |
| 6. Bias testing | `stage6-test-bias` | Report length/position/self-vendor bias diagnostics |
| 7. MT-Bench validation | `stage7-full` | Score MT-Bench and evaluate with frozen weights |

Each stage is implemented as a Typer command in `llm_eval/__main__.py`. All judge calls honour the `max_concurrent` option (CLI flag or config setting).

## Configuration Files

Located in `configs/`:

- `judges.yaml` – production judge panel definitions
- `dimensions_v2_enhanced.yaml` – default prompt/rubric set used in scoring
- `calibration.yaml` – phase 1 & 2 calibration settings (sampling, thresholds, concurrency)
- `datasets.yaml` – dataset paths and adapters
- `run.yaml` – evaluation pipeline defaults, including `judging.max_concurrent`

Tune sampling knobs for dry runs (e.g., `calibration.calibration.sample_size`, `pipeline.sample_size`).

## Project Layout

```
unified_framework/
├── llm_eval/                # Core Python package
│   ├── datasets/           # Dataset adapters (Arena, JudgeBench, MT-Bench, ...)
│   ├── judges/             # Judge interfaces + OpenAI/Anthropic/Gemini implementations
│   ├── orchestration/      # Config loader, pipeline, scoring utilities
│   ├── training/           # Feature extraction, weight learning, evaluation
│   └── ...
├── configs/                # YAML configuration files
├── data/                   # Downloaded datasets (ignored by Git)
├── runs/                   # Calibration & evaluation artifacts
├── docker-compose.yml      # Calibration + Stage 1-7 + dashboard services
├── Makefile                # Convenience commands (see above)
└── README.md               # This document
```

## Outputs

After `make e2e-all`, review the `runs/<timestamp>/` directory:

```
runs/<timestamp>/
  ├── prepared/              # Stage 1 outputs (Arena splits, MT-Bench copy)
  ├── scored/                # Stage 2 outputs (per-model dimension scores)
  ├── features/              # Stage 3 outputs (Δ-dimension feature JSONL)
  ├── artifacts/
  │   ├── weights.json       # Best weights + metrics (stage 4)
  │   ├── test_evaluation.json # Stage 5 metrics, bias diagnostics, sample rationales
  │   └── mtbench_evaluation.json # Stage 7 results
  └── report/                # HTML dashboard served by `make dashboard-up`
```

## Exploratory Data Analysis

Generate dataset-specific histograms and comparison plots with the dedicated CLI command:

```bash
python -m llm_eval dataset-eda \
  --arena-path data/arena/human_preferences.jsonl \
  --mt-bench-path data/mt_bench/question.jsonl \
  --mt-bench101-path data/mt_bench_101/questions.jsonl \
  --output-dir runs/eda
```

Artifacts include Plotly HTML charts (turn distributions, winner breakdowns, category counts) plus an `eda_summary.json` file referencing the derived statistics.

## Development Cheatsheet

```bash
# Optional local (non-Docker) usage
python -m llm_eval stage1-prepare --help
python -m llm_eval stage2-score --max-concurrent 8 --help

# Run unit tests & linters locally
make lint
make test
```

## License

Apache 2.0 – see [LICENSE](LICENSE).
