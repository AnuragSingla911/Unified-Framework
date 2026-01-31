-- Initialize database schema for LLM Evaluation Framework

-- Create schemas
CREATE SCHEMA IF NOT EXISTS evaluation;
CREATE SCHEMA IF NOT EXISTS calibration;

-- Table for storing evaluation runs
CREATE TABLE IF NOT EXISTS evaluation.runs (
    run_id VARCHAR(50) PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    config JSONB NOT NULL,
    status VARCHAR(20) DEFAULT 'pending',
    completed_at TIMESTAMP
);

-- Table for storing dimension scores
CREATE TABLE IF NOT EXISTS evaluation.dimension_scores (
    id SERIAL PRIMARY KEY,
    run_id VARCHAR(50) REFERENCES evaluation.runs(run_id),
    conv_id VARCHAR(100) NOT NULL,
    dimension VARCHAR(50) NOT NULL,
    judge_id VARCHAR(100) NOT NULL,
    raw_score DECIMAL(3,2),
    normalized_score DECIMAL(5,4),
    abstained BOOLEAN DEFAULT FALSE,
    rationale TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT unique_score UNIQUE (run_id, conv_id, dimension, judge_id)
);

-- Table for storing judge profiles
CREATE TABLE IF NOT EXISTS calibration.judge_profiles (
    judge_id VARCHAR(100) PRIMARY KEY,
    accuracy DECIMAL(5,4),
    position_bias DECIMAL(5,4),
    verbosity_bias DECIMAL(5,4),
    self_preference DECIMAL(5,4),
    mean_score DECIMAL(3,2),
    std_score DECIMAL(3,2),
    abstention_rate DECIMAL(5,4),
    passed_calibration BOOLEAN,
    calibrated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Table for storing aggregated scores
CREATE TABLE IF NOT EXISTS evaluation.aggregated_scores (
    id SERIAL PRIMARY KEY,
    run_id VARCHAR(50) REFERENCES evaluation.runs(run_id),
    model_id VARCHAR(100) NOT NULL,
    composite_score DECIMAL(5,4),
    rank INTEGER,
    dimension_scores JSONB,
    confidence_interval JSONB,
    method VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT unique_aggregated UNIQUE (run_id, model_id)
);

-- Table for storing pairwise comparisons
CREATE TABLE IF NOT EXISTS evaluation.pairwise_comparisons (
    id SERIAL PRIMARY KEY,
    run_id VARCHAR(50) REFERENCES evaluation.runs(run_id),
    conv_id VARCHAR(100) NOT NULL,
    model_a VARCHAR(100) NOT NULL,
    model_b VARCHAR(100) NOT NULL,
    winner VARCHAR(10),
    judge_id VARCHAR(100),
    dimension VARCHAR(50),
    rationale TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_scores_run ON evaluation.dimension_scores(run_id);
CREATE INDEX IF NOT EXISTS idx_scores_conv ON evaluation.dimension_scores(conv_id);
CREATE INDEX IF NOT EXISTS idx_scores_judge ON evaluation.dimension_scores(judge_id);
CREATE INDEX IF NOT EXISTS idx_aggregated_run ON evaluation.aggregated_scores(run_id);
CREATE INDEX IF NOT EXISTS idx_comparisons_run ON evaluation.pairwise_comparisons(run_id);

-- Create views for common queries
CREATE OR REPLACE VIEW evaluation.latest_runs AS
SELECT run_id, created_at, config->>'pipeline' as pipeline_config, status, completed_at
FROM evaluation.runs
ORDER BY created_at DESC
LIMIT 10;

CREATE OR REPLACE VIEW calibration.active_judges AS
SELECT judge_id, accuracy, passed_calibration, calibrated_at
FROM calibration.judge_profiles
WHERE passed_calibration = TRUE
ORDER BY accuracy DESC;

-- Grant permissions
GRANT ALL PRIVILEGES ON SCHEMA evaluation TO llmeval;
GRANT ALL PRIVILEGES ON SCHEMA calibration TO llmeval;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA evaluation TO llmeval;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA calibration TO llmeval;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA evaluation TO llmeval;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA calibration TO llmeval;

