"""Score normalization utilities."""

import numpy as np
from collections import defaultdict
from typing import Literal

from llm_eval.schema import DimensionScore, JudgeProfile


class ScoreNormalizer:
    """Normalize scores to account for judge-specific biases."""
    
    def __init__(self, method: Literal["z-score", "min-max", "none"] = "z-score"):
        """Initialize normalizer.
        
        Args:
            method: Normalization method
                - "z-score": Standardize to mean=0, std=1
                - "min-max": Scale to [0, 1]
                - "none": No normalization
        """
        self.method = method
        self.judge_stats: dict[str, dict[str, float]] = {}
    
    def fit(self, scores: list[DimensionScore]) -> None:
        """Compute normalization statistics from calibration scores.
        
        Args:
            scores: Calibration scores
        """
        # Group by judge
        by_judge: dict[str, list[float]] = defaultdict(list)
        
        for score in scores:
            if score.raw_score is not None and not score.abstained:
                by_judge[score.judge_id].append(score.raw_score)
        
        # Compute statistics per judge
        for judge_id, judge_scores in by_judge.items():
            if not judge_scores:
                continue
            
            self.judge_stats[judge_id] = {
                "mean": float(np.mean(judge_scores)),
                "std": float(np.std(judge_scores)),
                "min": float(np.min(judge_scores)),
                "max": float(np.max(judge_scores))
            }
    
    def fit_from_profiles(self, profiles: list[JudgeProfile]) -> None:
        """Fit from judge profiles instead of raw scores.
        
        Args:
            profiles: Judge calibration profiles
        """
        for profile in profiles:
            self.judge_stats[profile.judge_id] = {
                "mean": profile.mean_score,
                "std": profile.std_score,
                "min": 1.0,  # Assumed min
                "max": 5.0   # Assumed max
            }
    
    def normalize(self, scores: list[DimensionScore]) -> list[DimensionScore]:
        """Normalize scores using fitted statistics.
        
        Args:
            scores: Scores to normalize
            
        Returns:
            Normalized scores
        """
        if self.method == "none":
            return scores
        
        normalized = []
        for score in scores:
            if score.abstained or score.raw_score is None:
                normalized.append(score)
                continue
            
            if score.judge_id not in self.judge_stats:
                # No stats available, keep original
                normalized.append(score)
                continue
            
            stats = self.judge_stats[score.judge_id]
            
            if self.method == "z-score":
                # Z-score normalization
                mean = stats["mean"]
                std = stats["std"]
                if std > 0:
                    normalized_value = (score.raw_score - mean) / std
                else:
                    normalized_value = 0.0
            
            elif self.method == "min-max":
                # Min-max normalization to [0, 1]
                min_val = stats["min"]
                max_val = stats["max"]
                if max_val > min_val:
                    normalized_value = (score.raw_score - min_val) / (max_val - min_val)
                else:
                    normalized_value = 0.5
            
            else:
                normalized_value = score.raw_score
            
            # Create normalized score (store in raw_score field)
            normalized.append(DimensionScore(
                conv_id=score.conv_id,
                unit=score.unit,
                unit_index=score.unit_index,
                dimension=score.dimension,
                judge_id=score.judge_id,
                raw_score=float(normalized_value) if self.method == "min-max" else score.raw_score,
                rationale=score.rationale,
                abstained=False
            ))
            
            # Store normalized value in metadata if needed
            if self.method == "z-score":
                # For z-scores, we might want to store separately
                # For now, keep raw_score as original and add meta field
                pass
        
        return normalized
    
    def aggregate_by_dimension(
        self,
        scores: list[DimensionScore],
        method: Literal["mean", "median", "trimmed_mean"] = "mean",
        trim_percent: float = 0.1
    ) -> dict[tuple[str, str], float]:
        """Aggregate scores by conversation and dimension.
        
        Args:
            scores: Scores to aggregate
            method: Aggregation method
            trim_percent: Percent to trim for trimmed_mean
            
        Returns:
            Dictionary mapping (conv_id, dimension) to aggregated score
        """
        # Group by (conv_id, dimension)
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        
        for score in scores:
            if score.raw_score is not None and not score.abstained:
                key = (score.conv_id, score.dimension)
                grouped[key].append(score.raw_score)
        
        # Aggregate
        aggregated = {}
        for key, values in grouped.items():
            if not values:
                continue
            
            if method == "mean":
                aggregated[key] = float(np.mean(values))
            elif method == "median":
                aggregated[key] = float(np.median(values))
            elif method == "trimmed_mean":
                # Remove top and bottom trim_percent
                sorted_values = sorted(values)
                n_trim = int(len(sorted_values) * trim_percent)
                if n_trim > 0:
                    trimmed = sorted_values[n_trim:-n_trim]
                else:
                    trimmed = sorted_values
                aggregated[key] = float(np.mean(trimmed)) if trimmed else float(np.mean(values))
        
        return aggregated

