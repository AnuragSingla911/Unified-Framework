"""Tests for scoring and aggregation."""

import pytest
import numpy as np
from llm_eval.schema import DimensionScore, JudgeProfile
from llm_eval.scoring import ScoreNormalizer, CompositeAggregator, BradleyTerryRanker, BootstrapCI


class TestScoreNormalizer:
    """Tests for ScoreNormalizer."""
    
    @pytest.fixture
    def sample_scores(self):
        """Sample scores for testing."""
        return [
            DimensionScore(
                conv_id=f"conv_{i}",
                unit="conversation",
                dimension="relevance",
                judge_id="judge_a",
                raw_score=float(i % 5 + 1)
            )
            for i in range(20)
        ]
    
    def test_fit_normalizer(self, sample_scores):
        """Test fitting normalizer."""
        normalizer = ScoreNormalizer(method="z-score")
        normalizer.fit(sample_scores)
        assert "judge_a" in normalizer.judge_stats
        assert "mean" in normalizer.judge_stats["judge_a"]
    
    def test_normalize_scores(self, sample_scores):
        """Test score normalization."""
        normalizer = ScoreNormalizer(method="z-score")
        normalizer.fit(sample_scores)
        normalized = normalizer.normalize(sample_scores)
        assert len(normalized) == len(sample_scores)


class TestCompositeAggregator:
    """Tests for CompositeAggregator."""
    
    @pytest.fixture
    def dimension_scores(self):
        """Sample dimension scores."""
        return {
            "model_a": {"relevance": 4.5, "coherence": 4.0, "factuality": 3.5, "helpfulness": 4.2},
            "model_b": {"relevance": 3.8, "coherence": 4.2, "factuality": 4.5, "helpfulness": 3.9},
            "model_c": {"relevance": 4.0, "coherence": 3.5, "factuality": 4.0, "helpfulness": 4.5}
        }
    
    def test_equal_weights_aggregation(self, dimension_scores):
        """Test equal weights aggregation."""
        aggregator = CompositeAggregator(method="equal")
        aggregator.fit(dimension_scores)
        results = aggregator.aggregate(dimension_scores)
        
        assert len(results) == 3
        assert all(r.rank >= 1 for r in results)
        assert results[0].rank == 1  # Best model
    
    def test_pca_aggregation(self, dimension_scores):
        """Test PCA-based aggregation."""
        aggregator = CompositeAggregator(method="pca")
        aggregator.fit(dimension_scores)
        weights = aggregator.get_weights()
        
        # Weights should sum to 1
        assert abs(sum(weights.values()) - 1.0) < 0.01


class TestBradleyTerryRanker:
    """Tests for Bradley-Terry ranking."""
    
    @pytest.fixture
    def sample_comparisons(self):
        """Sample pairwise comparisons."""
        from llm_eval.schema import PairwiseComparison
        return [
            PairwiseComparison(
                conv_id="c1",
                model_a="model_a",
                model_b="model_b",
                winner="model_a",
                judge_id="judge_1"
            ),
            PairwiseComparison(
                conv_id="c2",
                model_a="model_a",
                model_b="model_c",
                winner="model_a",
                judge_id="judge_1"
            ),
            PairwiseComparison(
                conv_id="c3",
                model_a="model_b",
                model_b="model_c",
                winner="model_b",
                judge_id="judge_1"
            )
        ]
    
    def test_bradley_terry_fit(self, sample_comparisons):
        """Test Bradley-Terry fitting."""
        ranker = BradleyTerryRanker()
        ranker.fit(sample_comparisons)
        assert len(ranker.model_skills) == 3
    
    def test_bradley_terry_rank(self, sample_comparisons):
        """Test Bradley-Terry ranking."""
        ranker = BradleyTerryRanker()
        ranker.fit(sample_comparisons)
        rankings = ranker.rank(sample_comparisons)
        
        assert len(rankings) == 3
        assert rankings[0].rank == 1
        # Model A should be ranked first (won all comparisons)
        assert rankings[0].model_id == "model_a"


class TestBootstrapCI:
    """Tests for bootstrap confidence intervals."""
    
    def test_compute_ci(self):
        """Test bootstrap CI computation."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0] * 10
        bootstrap = BootstrapCI(n_resamples=100, seed=42)
        
        point, lower, upper = bootstrap.compute_ci(data, lambda x: sum(x) / len(x))
        
        assert lower <= point <= upper
        assert abs(point - 3.0) < 0.1
    
    def test_e_values(self):
        """Test e-value computation."""
        model_a_scores = [4.0, 4.5, 4.2, 4.3, 4.1]
        model_b_scores = [3.0, 3.2, 3.1, 3.3, 2.9]
        
        bootstrap = BootstrapCI(n_resamples=100, seed=42)
        e_values = bootstrap.compute_e_values(model_a_scores, model_b_scores)
        
        assert "observed_difference" in e_values
        assert "e_value" in e_values
        assert e_values["observed_difference"] > 0  # Model A better

