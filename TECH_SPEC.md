# Unified Multi-Turn LLM Evaluation Framework – Implementation Specification

This document expands the original technical overview with thesis-ready structure, subsections, and experiment guidance. Each section can map directly to implementation chapters, appendices, or methodological footnotes.

## 1. Purpose, Scope, and Audience
### 1.1 Objectives
- Deliver an end-to-end, reproducible framework for benchmarking multi-turn chat assistants using calibrated LLM judges.
- Provide sufficient low-level detail (modules, data contracts, control flow) to write a thesis implementation section without reverse-engineering the codebase.
- Capture operational guidance for researchers replicating or extending the experiments.

### 1.2 Intended Readers
- Thesis committees and reviewers evaluating methodological rigor.
- Researchers extending the framework with new judges, datasets, or evaluation dimensions.
- Engineers integrating the evaluation outputs with dashboards or experiment trackers.

### 1.3 Interfaces & Invocation Modes
- Typer CLI entry point: `python -m llm_eval <command> [flags]`.
- Docker/Make workflows: `make calibration`, `make e2e-all`, `make dashboard-up`. Make targets wrap the same Typer commands with additional environment setup.

## 2. Technology Stack & Tools
### 2.1 Core Technologies
- **Python 3.11+**: Primary implementation language with type hints via Pydantic v2 for schema validation.
- **Docker & Docker Compose**: Containerization for reproducible execution environments. Multi-stage Dockerfile supports development, production, and dashboard builds.
- **Make**: Build automation and workflow orchestration (`make calibration`, `make e2e-all`, etc.).

### 2.2 Key Python Libraries
- **Data Processing**: `pandas>=2.0.0`, `pyarrow>=12.0.0`, `numpy>=1.24.0` for structured data manipulation and Parquet I/O.
- **Statistical Analysis**: `scipy>=1.10.0`, `statsmodels>=0.14.0` for regression, bootstrap confidence intervals, and hypothesis testing.
- **Machine Learning**: `scikit-learn>=1.3.0` for PCA-based weight learning and logistic regression.
- **LLM APIs**: `openai>=1.0.0`, `anthropic>=0.25.0`, `google-genai>=0.2.0` for judge implementations.
- **Async & HTTP**: `httpx>=0.24.0`, `aiofiles>=23.0.0`, `anyio>=3.7.0` for concurrent API calls and I/O.
- **Visualization**: `plotly>=5.14.0`, `matplotlib>=3.7.0`, `seaborn>=0.12.0` for dashboard generation and thesis figures.
- **CLI & Configuration**: `typer>=0.9.0`, `rich>=13.0.0`, `pyyaml>=6.0` for command-line interface and YAML config parsing.
- **Schema Validation**: `pydantic>=2.0.0`, `pydantic-settings>=2.0.0` for type-safe data models and configuration management.
- **Utilities**: `tenacity>=8.2.0` for retry logic, `tqdm>=4.65.0` for progress bars, `python-dotenv>=1.0.0` for environment variable management.

### 2.3 Development & Testing Tools
- **Linting & Type Checking**: `ruff>=0.0.275` for code formatting and linting, `mypy>=1.4.0` for static type checking.
- **Testing**: `pytest>=7.4.0`, `pytest-asyncio>=0.21.0`, `pytest-mock>=3.11.0`, `pytest-cov>=4.1.0` for unit and integration tests.

### 2.4 Infrastructure Components
- **Web Server**: Nginx (in dashboard Docker stage) for serving static HTML dashboards.
- **Container Orchestration**: Docker Compose profiles (`calibration`, `e2e`, `dashboard`) for multi-container workflows.

## 3. High-Level Architecture
### 3.1 Component Topology
1. **CLI + Orchestration** (`llm_eval/__main__.py`, `llm_eval/orchestration/pipeline.py`): Parses configs, builds dependency graph, drives stage execution.
2. **Configuration Layer** (`configs/*.yaml`, `llm_eval/config/loader.py`): Normalizes YAML schemas and exposes strongly typed objects (datasets, judges, run settings, dimensions).
3. **Dataset Adapters** (`llm_eval/datasets/*`): Materialize conversation pairs with metadata (question id, roles, source dataset).
4. **Judge Subsystem** (`llm_eval/judges/*`): Wraps OpenAI, Anthropic, and mock judges with retry, timeout, and abstention handling.
5. **Scoring & Analytics** (`llm_eval/scoring/*`, `llm_eval/analysis/*`): Normalization, aggregation, ranking, bias diagnostics, dashboard generation.
6. **Run Registry** (`llm_eval/orchestration/run_registry.py`): Creates `runs/<timestamp>/` tree, writes stage artifacts with provenance metadata.

### 3.2 Control Flow Narrative
```
Typer CLI → ConfigLoader → EvaluationPipeline
  ├─ Stage 1: Dataset prep (Arena + MT-Bench adapters)
  ├─ Stage 2: Judge scoring (async fan-out)
  ├─ Stage 3: Feature extraction (delta features)
  ├─ Stage 4: Weight learning (PCA/logistic/equal)
  ├─ Stage 5: Test evaluation (Arena test split)
  ├─ Stage 6: Bias testing (detectors + regressions)
  └─ Stage 7: MT-Bench validation (frozen weights)
```

### 3.3 Data Persistence & Artifacts
- Every stage writes to `runs/<timestamp>/` with subfolders `prepared/`, `scored/`, `features/`, `artifacts/`, `report/`.
- Metadata JSON accompanies each artifact (input hashes, config digest, stage duration) enabling reproducible thesis appendices.

## 4. Configuration Contracts
### 4.1 Datasets (`configs/datasets.yaml`)
- Schema: `id`, `role`, `path_glob`, `adapter`, `adapter_params`.
- Roles control pipeline inclusion:
  - `calibration`: JudgeBench sampling with reproducible seeds.
  - `augmentation`: MultiChallenge enrichment for prompt tuning.
  - `benchmark`: Chatbot Arena train/test splits and MT-Bench variants.
- Adapter parameters expose low-level toggles (Arena filters by `question_id`, MultiChallenge sliding window size).

### 4.2 Judges (`configs/judges.yaml`)
- Fields: `judge_id`, `provider`, `model`, `temperature`, `max_retries`, `timeout_seconds`, `pricing_estimate`.
- Optional plugin stanza allows local or future APIs; CLI flags `--include-judges` and `--exclude-judges` filter at runtime.

### 4.3 Dimensions (`configs/dimensions.yaml`)
- Default rubrics: relevance, coherence, instruction adherence, factuality, safety, persona_tone, helpfulness, efficiency.
- Each entry defines:
  - Prompt template with few-shot exemplars.
  - Scoring scale (Likert 1–5 or binary, encoded as dictionaries).
  - Normalization strategy (e.g., `higher_is_better`, `invert_sign`).

### 4.4 Run Settings (`configs/run.yaml`)
- Central contract linking:
  - Stage enablement flags (`pipeline.stages` array).
  - Random seeds + dataset offsets per prompt version.
  - Judging concurrency (`judging.max_concurrent`, `judging.semaphore_timeout`).
  - Normalization method (`zscore_from_calibration`, `minmax`).
  - Bias detectors toggles and regression covariates.
  - Aggregation/weighting strategy list with hyperparameters.

## 5. Judge Calibration Workflow
### 5.1 Phase 1 – Judge Filtering (`calibrate_judges`)
1. `CalibrationDatasetLoader` ingests JudgeBench calibration subset according to `dataset.role == calibration`.
2. `EvaluationPipeline.run_calibration` dispatches parallel judge calls with deterministic seeds.
3. `JudgeCalibrator` computes:
   - Accuracy vs. gold references (≥60% threshold).
   - Abstention rate (≤20% threshold) flagged via `DimensionScore.abstained`.
   - Bias indicators (position preference, leniency).
4. Results serialized to `runs/<ts>/calibration/judge_profiles.json` with summary tables for thesis figures.

### 5.2 Phase 2 – Prompt Optimization (`calibrate_prompts`)
1. Replays JudgeBench using multiple dimension prompt variants (V1/V2/V3) controlled via `dimensions.yaml`.
2. `PromptSelector` compares per-dimension accuracy/variance and updates `configs/dimensions.yaml` with the winning template.
3. Seed offsets ensure each prompt variant sees the same conversation ordering, enabling matched-pairs statistical tests (paired t-test or Wilcoxon).

### 5.3 Implementation Notes
- All calibration runs compute SHA256 digests of prompt text and dataset samples to guarantee reproducibility claims in the thesis appendix.
- Optional flag `--profile-dimensions` enables per-dimension judge filtering for fine-grained prompt tuning.

## 6. End-to-End Pipeline Stages
Use `make e2e-stageN` or `make e2e-all`; each stage can be referenced explicitly in thesis sections.

### Stage 1 – Dataset Preparation (`stage1-prepare`)
**Implementation Details:**
- `ArenaSplitter` (in `llm_eval/training/arena_splitter.py`) performs train/test split with strict question-level isolation:
  1. **Question ID Grouping**: Groups all pairwise comparisons by `question_id` (or `id` field) into a dictionary `question_groups: dict[str, list[dict]]`. This ensures that all comparisons sharing the same question are kept together.
  2. **80-20 Split**: Default `train_ratio=0.8` (configurable via constructor). The splitter:
     - Extracts unique `question_id` values from grouped data.
     - Shuffles question IDs using `random.shuffle()` with seed (default `seed=42` for reproducibility).
     - Computes split index: `split_idx = int(len(question_ids) * 0.8)`.
     - Assigns first 80% of question IDs to train set, remaining 20% to test set.
  3. **Leakage Prevention**: All comparisons with the same `question_id` are assigned to the same split (train or test). This prevents data leakage where a question appears in both train and test sets, which would inflate performance metrics.
  4. **Statistics Generation**: Computes and saves `split_stats.json` containing:
     - Total items and unique questions counts.
     - Train/test question counts and item counts.
     - Actual train ratio (may differ slightly from 0.8 due to integer rounding).
     - Winner distribution (`model_a`, `model_b`, `tie`) per split for balance verification.
     - Seed value for reproducibility.
- **Output Files**:
  - `prepared/arena_train.jsonl`: JSONL format, one pairwise comparison per line.
  - `prepared/arena_test.jsonl`: JSONL format, one pairwise comparison per line.
  - `prepared/mt_bench.jsonl`, `prepared/mt_bench_101.jsonl`: Direct copies from source datasets (no splitting needed).
  - `prepared/split_stats.json`: Split statistics and metadata.
- **Data Schema**: Each JSONL entry contains `question_id`, `model_a`, `model_b`, `winner`, `conversation_a`, `conversation_b`, and optional metadata fields.
- **Filtering**: Optional `drop_both_bad` filter (via `datasets.yaml` params) removes comparisons where both models received ratings ≤2.

### Stage 2 – Scoring (`stage2-score`)
**Implementation Details:**
- **Async Execution Model**: Uses Python `asyncio` with `asyncio.Semaphore(judging.max_concurrent)` to cap concurrent API calls. Default `max_concurrent=4` (configurable via `run.yaml`).
- **Task Fan-Out**: Creates async tasks for each `(dialogue, judge, dimension)` tuple. Each task:
  1. Constructs prompt using `PromptBuilder` with few-shot exemplars from `dimensions.yaml`.
  2. Calls judge API (OpenAI, Anthropic, or mock) via `httpx.AsyncClient` with timeout.
  3. Parses response to extract score, confidence, and rationale.
  4. Records latency in milliseconds for performance monitoring.
- **Retry Logic**: Uses `tenacity` library with exponential backoff:
  - Initial retry delay: 1 second.
  - Max retries: `judge.max_retries` (default 3).
  - Backoff multiplier: 2x per attempt.
  - Retries on `httpx.TimeoutException`, `httpx.HTTPStatusError` (5xx), and transient API errors.
- **Error Handling**:
  - On final failure after retries: creates `DimensionScore` with `abstained=True`, `score=None`, and error message in `rationale`.
  - Pipeline continues processing remaining tasks (non-blocking failures).
  - Aggregated failure statistics logged to `runs/<ts>/logs/stage2_errors.json`.
- **Output Schema** (`scored/*.jsonl`): Each line is a JSON object with:
  - `conversation_id`: Unique identifier for the dialogue pair.
  - `model_a`, `model_b`: Model identifiers.
  - `judge_id`: Judge identifier (e.g., `gpt-4-judge`, `claude-3-judge`).
  - `dimension_id`: Dimension name (e.g., `relevance`, `coherence`).
  - `score`: Float in [1, 5] (Likert scale) or binary [0, 1].
  - `confidence`: Float in [0, 1] (optional, judge-provided).
  - `rationale`: String explaining the score.
  - `latency_ms`: Integer milliseconds for API call duration.
  - `abstained`: Boolean flag indicating judge declined to score.
  - `timestamp`: ISO 8601 timestamp of scoring.
- **Resource Management**: Each judge maintains a single `httpx.AsyncClient` session. Sessions are closed gracefully after all tasks complete to prevent socket leaks.

### Stage 3 – Feature Extraction (`stage3-extract-features`)
**Implementation Details:**
- **Delta Feature Computation**: For each pairwise comparison:
  1. Loads normalized scores from Stage 2 output (`scored/*.jsonl`).
  2. Groups scores by `conversation_id` and `dimension_id`.
  3. Computes `delta_<dimension>` = `score(model_a)` − `score(model_b)` for each dimension.
  4. Handles missing scores: if either model's score is `None` (abstained), sets delta to `NaN` and flags in metadata.
- **Auxiliary Features**:
  - `token_len_ratio`: `len(model_a_tokens) / len(model_b_tokens)` (log-transformed to handle skew).
  - `turn_depth`: Number of turns in the conversation (integer).
  - `position_a`: Binary indicator (1 if model_a in first position, 0 otherwise).
  - `num_turns`: Total number of exchanges in the dialogue.
  - `category`: Dialogue category (e.g., `coding`, `math`, `writing`) if available.
- **Data Format**: Writes Parquet files using `pyarrow` for efficient columnar storage:
  - `features/arena_train_features.jsonl`: Delta features for train split.
  - `features/arena_test_features.jsonl`: Delta features for test split.
  - Schema metadata saved as JSON: column names, dtypes, nullability, and feature descriptions.
- **Validation**: Checks for feature completeness (warns if >10% missing deltas) and logs feature statistics (mean, std, min, max) to `features/feature_stats.json`.

### Stage 4 – Weight Learning (`stage4-learn-weights`)
**Implementation Details:**
- **Input Data**: Loads delta features from Stage 3 (`features/arena_train_features.jsonl`) and human preference labels (`winner` field: `model_a`, `model_b`, or `tie`).
- **Weight Learning Algorithms** (implemented in `llm_eval/scoring/aggregation.py`):
  1. **Equal Weights** (baseline): All dimensions receive weight `1.0 / num_dimensions`. No training required.
  2. **PCA-Derived Weights**:
     - Standardizes delta features (mean=0, std=1).
     - Applies `sklearn.decomposition.PCA` with `n_components=1`.
     - Extracts first principal component loadings as dimension weights.
     - Normalizes weights to sum to 1.0.
  3. **Logistic Regression Weights**:
     - Binary classification: `y = 1` if `winner == model_a`, `y = 0` if `winner == model_b` (ties excluded).
     - Features: delta values for all dimensions plus auxiliary features (token_len_ratio, turn_depth).
     - Trains `sklearn.linear_model.LogisticRegression` with L2 regularization (`C=1.0`).
     - Extracts coefficients for dimension deltas as weights (ignores auxiliary feature coefficients).
     - Normalizes weights to sum to 1.0.
  4. **AHP (Analytic Hierarchy Process) Weights**: Manual weights from `run.yaml` `aggregation.ahp_weights` (no learning).
- **Fairness Guardrails**:
  - Checks: `max(weights) / min(weights) < weight_cap` (default `weight_cap=5.0`).
  - If violated, logs warning to `artifacts/fairness_checks.json` and optionally falls back to equal weights.
- **Output Schema** (`artifacts/weights.json`):
  ```json
  {
    "algorithm": "logistic_regression",
    "weights": {"relevance": 0.15, "coherence": 0.18, ...},
    "hyperparameters": {"C": 1.0, "max_iter": 1000},
    "training_metrics": {"accuracy": 0.72, "n_samples": 5000},
    "fairness_check": {"passed": true, "max_ratio": 3.2},
    "timestamp": "2024-01-15T10:30:00Z"
  }
  ```

### Stage 5 – Test Evaluation (`stage5-evaluate-test`)
**Implementation Details:**
- **Weight Application**:
  1. Loads weights from `artifacts/weights.json` (frozen from Stage 4).
  2. Loads test split delta features from `features/arena_test_features.jsonl`.
  3. Computes composite score per comparison: `composite = sum(weight[dim] * delta[dim] for dim in dimensions)`.
  4. Predicts winner: `model_a` if `composite > 0`, `model_b` if `composite < 0`, `tie` if `abs(composite) < tie_threshold` (default 0.1).
- **Per-Model Aggregation**:
  - Groups comparisons by model pairs.
  - Computes win rates: `wins(model_x) / total_comparisons(model_x)`.
  - Aggregates dimension scores: mean normalized score per model per dimension.
- **Bootstrap Confidence Intervals**:
  - Resamples test comparisons with replacement `B=1000` times (configurable via `run.yaml`).
  - For each bootstrap sample, recomputes win rates and composite scores.
  - Extracts 2.5th and 97.5th percentiles as 95% confidence intervals.
  - Uses `scipy.stats.bootstrap` for percentile method.
- **Output Files**:
  - `artifacts/test_evaluation.json`: JSON object with:
    - `model_rankings`: List of models sorted by composite score with CI bounds.
    - `dimension_scores`: Per-model mean scores per dimension.
    - `win_rates`: Pairwise win rates with bootstrap CIs.
    - `correlation_with_human`: Spearman ρ between predicted and human preferences.
  - `artifacts/test_rationales/`: Optional directory with one JSONL file per dimension containing judge rationales for qualitative analysis.

### Stage 6 – Bias Testing (`stage6-test-bias`)
**Implementation Details:**
- **Bias Detection Modules** (in `llm_eval/judges/bias.py`):
  1. **Length Bias**:
     - Computes Pearson correlation: `corr(score_delta, token_len_ratio)`.
     - Null hypothesis: `ρ = 0` (no length bias).
     - Reports p-value and effect size (Cohen's d).
  2. **Position Bias**:
     - Binary indicator: `position_a = 1` if model_a in first position, else 0.
     - Two-sample t-test: `mean(score_delta | position_a=1) vs mean(score_delta | position_a=0)`.
     - Reports t-statistic, p-value, and mean difference.
  3. **Self-Preference Bias**:
     - Groups by judge provider (e.g., `openai`, `anthropic`).
     - For each provider, checks if judges prefer outputs from same provider's models.
     - Computes win rate: `wins(same_provider_model) / total_comparisons(same_provider_judge)`.
     - Compares to baseline win rate (50%) using binomial test.
  4. **Verbosity Bias**:
     - Linear regression: `score_delta ~ β₀ + β₁ * token_len_diff + β₂ * num_turns + ε`.
     - Uses `statsmodels.OLS` for coefficient estimation.
     - Reports β₁ coefficient, p-value, and R².
- **Regression-Based Correction** (if `bias.correct=true` in `run.yaml`):
  - Fits bias correction model: `corrected_score = raw_score - β₁ * token_len_diff - β₂ * position_effect`.
  - Recomputes rankings with corrected scores.
  - Saves before/after comparison to `bias/correction_comparison.json`.
- **Output Files**:
  - `bias/regression_report.csv`: CSV with columns `bias_type`, `coefficient`, `p_value`, `effect_size`, `significant` (p < 0.05).
  - `bias/bias_summary.json`: Aggregated statistics and recommended mitigations.

### Stage 7 – MT-Bench Validation (`stage7-full`)
**Implementation Details:**
- **Cross-Benchmark Validation**:
  1. Loads frozen weights from `artifacts/weights.json` (no retraining).
  2. Scores MT-Bench and MT-Bench-101 dialogues using same judge pool and dimensions as Arena evaluation.
  3. Applies learned weights to compute composite scores per model.
  4. Generates model rankings for MT-Bench benchmarks.
- **Ranking Correlation Analysis**:
  - Extracts model rankings from Arena test evaluation and MT-Bench evaluation.
  - Computes Kendall's τ (rank correlation, handles ties) and Spearman's ρ (monotonic relationship).
  - Uses `scipy.stats.kendalltau` and `scipy.stats.spearmanr`.
  - Reports correlation coefficients, p-values, and interpretation (strong/moderate/weak correlation).
- **Output Files**:
  - `artifacts/mtbench_evaluation.json`: Same schema as `test_evaluation.json` but for MT-Bench datasets.
  - `report/correlation.json`: JSON object with:
    - `arena_vs_mtbench`: {`kendall_tau`: 0.65, `spearman_rho`: 0.72, `p_value`: 0.001}.
    - `arena_vs_mtbench101`: Similar structure.
    - `interpretation`: Human-readable summary of correlation strength.
  - `report/ranking_comparison_plot.png`: Visualization showing Arena vs. MT-Bench model rankings side-by-side.

## 7. Low-Level Implementation Details
### 7.1 Concurrency, Retries, and Resource Hygiene
- `JudgeClient` instances maintain aiohttp sessions; graceful shutdown closes HTTP clients to avoid dangling sockets.
- Timeouts escalate into abstentions to keep throughput predictable.
- Central logging captures per-judge latency histograms for diagnosing throttling in thesis experiments.

### 7.2 Normalization Pipeline
- `ScoreNormalizer` loads calibration statistics (`mean`, `std`) per judge × dimension.
- Normalization occurs post-scoring but pre-aggregation to decouple judge drift from downstream weighting.
- Configurable fallback: If calibration stats missing, default to min-max normalization within the run and mark outputs with `normalization_warning=true`.

### 7.3 Aggregation & Ranking
- `CompositeAggregator` aggregates normalized dimension scores per model, applying selected weight profile.
- `BradleyTerryRanker` ingests pairwise preferences to produce global rankings and win-rate estimates.
- `BootstrapCI` wraps ranking outputs with percentile-based CIs, enabling statements like “Model X outperforms Model Y with 95% confidence” in thesis prose.

### 7.4 Bias Analysis Implementation
- Feature matrix assembled from Stage 3 deltas plus metadata (position, turn length, prompt variant).
- Regression implemented with statsmodels-style OLS; effect sizes exported for plot generation.
- Detectors annotate flagged biases with recommended mitigations (e.g., swap positions, length normalization).

### 7.5 Reporting Stack
- `DashboardGenerator` composes HTML dashboards using Plotly + FastAPI static hosting.
- Make target `make dashboard-up` runs `uvicorn report.server:app --port 8080`, serving calibration curves, heatmaps, ranking plots, and bias diagnostics.

## 8. Experiments & Validation Narratives
### 8.1 Calibration Experiments
- Experiment IDs: `CAL-<date>-V<dimension_version>`.
- Metrics recorded: accuracy, abstention, bias indicators, latency, cost estimates.
- Thesis narrative: demonstrate how thresholds filter underperforming judges and justify chosen prompt rubric.

### 8.2 End-to-End Evaluation Experiments
- Benchmark runs denoted `E2E-<dataset_role>-<weights_strategy>`.
- Track:
  - Number of dialogues scored per judge/dimension.
  - Runtime per stage and cloud cost (estimated via `judge.pricing_estimate` × tokens).
  - Bootstrap CI widths to argue statistical robustness.

### 8.3 Bias Mitigation Studies
- Ablation toggles bias detectors/regressions to quantify effect on final rankings.
- Provide before/after correlation matrices between Arena and MT-Bench to evidence improvements.

### 8.4 Reproducibility Artifacts
- Each experiment stores:
  - `config_digest.json` (SHA256 of combined configs).
  - `git_rev.txt`.
  - `environment.txt` (Python deps via `pip freeze`).
- Supports thesis appendices and replication packages.

## 9. Operational Procedures
### 9.1 Environment Setup
- `make setup` (installs poetry/venv dependencies).
- `make download-datasets` (fetches Chatbot Arena, MT-Bench artefacts).
- `make docker-build` for containerized execution.

### 9.2 Calibration & Evaluation Commands
- `make calibration` = `python -m llm_eval calibrate_judges` + `calibrate_prompts`.
- `make e2e-stageN` sequentially runs each stage; `make e2e-all` chains them with resumable checkpoints.
- CLI flags of interest:
  - `--resume-from <stage>` for recovering interrupted runs.
  - `--max-concurrent <int>` to align with API quotas.

### 9.3 Monitoring & Debugging
- Structured logs via `loguru`; log level set through `LOG_LEVEL` env var.
- `runs/<ts>/logs/` retains per-stage logs and summarized failure reports for inclusion in thesis troubleshooting sections.

### 9.4 Dashboard Operations
- `make dashboard-up` serves reports at `http://localhost:8080`.
- `make dashboard-down` stops the server; artifacts remain static for archival.
- Dashboards include captions ready for thesis figures (calibration curves, ranking ladder, bias regression plots).

## 10. Thesis Integration Guidance
- Suggested chapter mapping:
  - Chapter 4: Methodology → Sections 2–6 of this document.
  - Chapter 5: Experiments → Section 7 (include figures/tables from `report/`).
  - Appendices: List config digests, dataset statistics, bias regression tables.
- Cite specific artifacts (`weights.json`, `test_evaluation.json`, `mtbench_evaluation.json`) when discussing quantitative outcomes.
- Leverage bias diagnostics and bootstrap intervals to articulate evaluator reliability and uncertainty.

## 11. Future Extensions
- Add local or open-weight judges by subclassing `BaseJudge` and registering in `judges.yaml`.
- Introduce new evaluation dimensions by appending to `configs/dimensions.yaml` and rerunning prompt calibration.
- Integrate external experiment trackers (Weights & Biases, MLflow) by extending `RunRegistry`.
- Explore causal bias corrections (e.g., inverse propensity weighting) by plugging additional regressors into Stage 6.

---

This expanded specification provides the section headings, subsections, experimental framing, and low-level implementation details required for a comprehensive thesis implementation chapter on the Unified Multi-Turn LLM Evaluation Framework.
