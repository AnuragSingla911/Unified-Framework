"""Bootstrap confidence intervals and significance testing."""

import numpy as np
from typing import Callable, Any

from llm_eval.schema import DimensionScore, BradleyTerryRanking


class BootstrapCI:
    """Bootstrap confidence intervals for model rankings."""
    
    def __init__(self, n_resamples: int = 1000, confidence_level: float = 0.95, seed: int = 42):
        """Initialize bootstrap.
        
        Args:
            n_resamples: Number of bootstrap resamples
            confidence_level: Confidence level (e.g., 0.95 for 95% CI)
            seed: Random seed
        """
        self.n_resamples = n_resamples
        self.confidence_level = confidence_level
        self.rng = np.random.default_rng(seed)
    
    def compute_ci(
        self,
        data: list[Any],
        statistic_fn: Callable[[list[Any]], float]
    ) -> tuple[float, float, float]:
        """Compute bootstrap confidence interval for a statistic.
        
        Args:
            data: Original data
            statistic_fn: Function to compute statistic from data
            
        Returns:
            Tuple of (point_estimate, lower_ci, upper_ci)
        """
        # Point estimate
        point_estimate = statistic_fn(data)
        
        # Bootstrap resamples
        bootstrap_stats = []
        n = len(data)
        
        for _ in range(self.n_resamples):
            # Resample with replacement
            resample_indices = self.rng.choice(n, size=n, replace=True)
            resample = [data[i] for i in resample_indices]
            
            # Compute statistic
            stat = statistic_fn(resample)
            bootstrap_stats.append(stat)
        
        # Compute percentiles
        alpha = 1 - self.confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_ci = float(np.percentile(bootstrap_stats, lower_percentile))
        upper_ci = float(np.percentile(bootstrap_stats, upper_percentile))
        
        return point_estimate, lower_ci, upper_ci
    
    def bootstrap_rankings(
        self,
        scores: list[DimensionScore],
        ranking_fn: Callable[[list[DimensionScore]], dict[str, float]]
    ) -> dict[str, tuple[float, float]]:
        """Bootstrap confidence intervals for model rankings.
        
        Args:
            scores: Dimension scores
            ranking_fn: Function that takes scores and returns {model_id: rank_score}
            
        Returns:
            Dictionary mapping model_id to (lower_ci, upper_ci) for rank scores
        """
        # Point estimates
        point_estimates = ranking_fn(scores)
        model_ids = list(point_estimates.keys())
        
        # Bootstrap
        bootstrap_results: dict[str, list[float]] = {m: [] for m in model_ids}
        n = len(scores)
        
        for _ in range(self.n_resamples):
            # Resample scores
            resample_indices = self.rng.choice(n, size=n, replace=True)
            resample = [scores[i] for i in resample_indices]
            
            # Compute rankings
            resample_ranks = ranking_fn(resample)
            
            for model_id in model_ids:
                bootstrap_results[model_id].append(resample_ranks.get(model_id, 0.0))
        
        # Compute CIs
        cis = {}
        alpha = 1 - self.confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        for model_id, values in bootstrap_results.items():
            lower_ci = float(np.percentile(values, lower_percentile))
            upper_ci = float(np.percentile(values, upper_percentile))
            cis[model_id] = (lower_ci, upper_ci)
        
        return cis
    
    def compute_e_values(
        self,
        model_a_scores: list[float],
        model_b_scores: list[float]
    ) -> dict[str, float]:
        """Compute e-values for comparing two models.
        
        E-values measure evidence strength for superiority.
        
        Args:
            model_a_scores: Scores for model A
            model_b_scores: Scores for model B
            
        Returns:
            Dictionary with e-values and statistics
        """
        # Ensure same length
        n = min(len(model_a_scores), len(model_b_scores))
        a_scores = np.array(model_a_scores[:n])
        b_scores = np.array(model_b_scores[:n])
        
        # Observed difference
        observed_diff = float(np.mean(a_scores - b_scores))
        
        # Bootstrap null distribution (no difference)
        pooled = np.concatenate([a_scores, b_scores])
        null_diffs = []
        
        for _ in range(self.n_resamples):
            # Shuffle pooled data
            shuffled = self.rng.permutation(pooled)
            group_a = shuffled[:n]
            group_b = shuffled[n:2*n]
            null_diff = float(np.mean(group_a - group_b))
            null_diffs.append(null_diff)
        
        # E-value: proportion of null >= observed
        if observed_diff > 0:
            e_value = np.mean(np.array(null_diffs) >= observed_diff)
        else:
            e_value = np.mean(np.array(null_diffs) <= observed_diff)
        
        return {
            "observed_difference": observed_diff,
            "e_value": float(e_value),
            "significant": e_value < 0.05,
            "n_comparisons": n
        }

