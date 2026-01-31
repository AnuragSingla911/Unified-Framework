"""Correlation analysis with human judgments."""

import numpy as np
from typing import Any
from scipy import stats

from llm_eval.schema import AggregatedScore, BradleyTerryRanking


class CorrelationAnalyzer:
    """Analyze correlation between automated scores and human judgments."""
    
    @staticmethod
    def compute_correlations(
        automated_scores: dict[str, float],
        human_scores: dict[str, float]
    ) -> dict[str, float]:
        """Compute correlation metrics between automated and human scores.
        
        Args:
            automated_scores: Dict mapping model_id -> automated score
            human_scores: Dict mapping model_id -> human score
            
        Returns:
            Dictionary of correlation metrics
        """
        # Find common models
        common_models = set(automated_scores.keys()) & set(human_scores.keys())
        
        if len(common_models) < 3:
            return {
                "pearson": 0.0,
                "spearman": 0.0,
                "kendall": 0.0,
                "n_models": len(common_models),
                "note": "Insufficient overlap for correlation"
            }
        
        # Extract paired values
        auto_values = [automated_scores[m] for m in common_models]
        human_values = [human_scores[m] for m in common_models]
        
        # Compute correlations
        pearson_r, pearson_p = stats.pearsonr(auto_values, human_values)
        spearman_r, spearman_p = stats.spearmanr(auto_values, human_values)
        kendall_tau, kendall_p = stats.kendalltau(auto_values, human_values)
        
        return {
            "pearson": float(pearson_r),
            "pearson_pvalue": float(pearson_p),
            "spearman": float(spearman_r),
            "spearman_pvalue": float(spearman_p),
            "kendall": float(kendall_tau),
            "kendall_pvalue": float(kendall_p),
            "n_models": len(common_models),
            "mae": float(np.mean(np.abs(np.array(auto_values) - np.array(human_values))))
        }
    
    @staticmethod
    def pairwise_agreement(
        automated_comparisons: list[tuple[str, str, str]],
        human_comparisons: list[tuple[str, str, str]]
    ) -> dict[str, Any]:
        """Compute agreement on pairwise comparisons.
        
        Args:
            automated_comparisons: List of (model_a, model_b, winner)
            human_comparisons: List of (model_a, model_b, winner)
            
        Returns:
            Agreement metrics
        """
        # Build lookup for automated comparisons
        auto_lookup: dict[tuple[str, str], str] = {}
        for model_a, model_b, winner in automated_comparisons:
            key = tuple(sorted([model_a, model_b]))
            auto_lookup[key] = winner
        
        # Compare with human
        agreements = 0
        total = 0
        
        for model_a, model_b, human_winner in human_comparisons:
            key = tuple(sorted([model_a, model_b]))
            
            if key in auto_lookup:
                auto_winner = auto_lookup[key]
                
                # Normalize winners (account for order)
                if auto_winner == human_winner:
                    agreements += 1
                elif auto_winner == "tie" or human_winner == "tie":
                    # Partial credit for ties
                    agreements += 0.5
                
                total += 1
        
        agreement_rate = agreements / total if total > 0 else 0.0
        
        return {
            "agreement_rate": float(agreement_rate),
            "n_comparisons": total,
            "n_agreements": int(agreements)
        }
    
    @staticmethod
    def cross_benchmark_consistency(
        rankings_by_benchmark: dict[str, dict[str, float]]
    ) -> dict[str, Any]:
        """Measure consistency of rankings across benchmarks.
        
        Args:
            rankings_by_benchmark: Dict mapping benchmark_name -> {model_id: score}
            
        Returns:
            Consistency metrics
        """
        if len(rankings_by_benchmark) < 2:
            return {"note": "Need at least 2 benchmarks"}
        
        benchmark_names = list(rankings_by_benchmark.keys())
        
        # Compute pairwise Kendall's tau
        pairwise_taus = []
        
        for i in range(len(benchmark_names)):
            for j in range(i + 1, len(benchmark_names)):
                bench_a = benchmark_names[i]
                bench_b = benchmark_names[j]
                
                # Get common models
                models_a = set(rankings_by_benchmark[bench_a].keys())
                models_b = set(rankings_by_benchmark[bench_b].keys())
                common = models_a & models_b
                
                if len(common) < 3:
                    continue
                
                # Extract rankings
                ranks_a = [rankings_by_benchmark[bench_a][m] for m in common]
                ranks_b = [rankings_by_benchmark[bench_b][m] for m in common]
                
                # Compute tau
                tau, _ = stats.kendalltau(ranks_a, ranks_b)
                pairwise_taus.append({
                    "benchmark_a": bench_a,
                    "benchmark_b": bench_b,
                    "kendall_tau": float(tau),
                    "n_common": len(common)
                })
        
        return {
            "pairwise_correlations": pairwise_taus,
            "mean_tau": float(np.mean([p["kendall_tau"] for p in pairwise_taus])) if pairwise_taus else 0.0,
            "n_benchmarks": len(benchmark_names)
        }
    
    @staticmethod
    def dimension_importance(
        dimension_scores: dict[str, dict[str, float]],
        human_scores: dict[str, float],
        dimensions: list[str]
    ) -> dict[str, float]:
        """Analyze which dimensions correlate most with human judgments.
        
        Args:
            dimension_scores: Dict mapping model_id -> {dimension: score}
            human_scores: Dict mapping model_id -> human score
            dimensions: List of dimension names
            
        Returns:
            Correlation per dimension
        """
        common_models = set(dimension_scores.keys()) & set(human_scores.keys())
        
        if len(common_models) < 3:
            return {dim: 0.0 for dim in dimensions}
        
        importance = {}
        
        for dim in dimensions:
            # Extract dimension scores
            dim_values = []
            human_values = []
            
            for model in common_models:
                if dim in dimension_scores[model]:
                    dim_values.append(dimension_scores[model][dim])
                    human_values.append(human_scores[model])
            
            if len(dim_values) >= 3:
                corr, _ = stats.spearmanr(dim_values, human_values)
                importance[dim] = float(abs(corr))  # Absolute correlation
            else:
                importance[dim] = 0.0
        
        return importance

