"""Meta-evaluation metrics for judge quality."""

import numpy as np
from typing import Any
from collections import defaultdict

from llm_eval.schema import DimensionScore, Dialogue, JudgeProfile


class MetaEvaluator:
    """Evaluate evaluation quality through meta-metrics."""
    
    @staticmethod
    def inter_judge_agreement(
        scores: list[DimensionScore],
        method: str = "icc"
    ) -> dict[str, float]:
        """Compute inter-judge agreement.
        
        Args:
            scores: Dimension scores from multiple judges
            method: Agreement metric ("icc", "krippendorff", "fleiss")
            
        Returns:
            Agreement statistics
        """
        # Group by (conv_id, dimension)
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        
        for score in scores:
            if score.raw_score is not None and not score.abstained:
                key = (score.conv_id, score.dimension)
                grouped[key].append(score.raw_score)
        
        # Compute ICC (simplified)
        if method == "icc":
            return MetaEvaluator._compute_icc(grouped)
        else:
            return {"agreement": 0.0, "method": method, "note": "Not implemented"}
    
    @staticmethod
    def _compute_icc(grouped: dict[tuple[str, str], list[float]]) -> dict[str, float]:
        """Compute Intraclass Correlation Coefficient."""
        # Simplified ICC calculation
        all_variances = []
        all_means = []
        
        for scores in grouped.values():
            if len(scores) > 1:
                all_variances.append(np.var(scores))
                all_means.append(np.mean(scores))
        
        if not all_variances:
            return {"icc": 0.0, "note": "Insufficient data"}
        
        # Between-group variance
        grand_mean = np.mean(all_means)
        between_var = np.var(all_means)
        
        # Within-group variance
        within_var = np.mean(all_variances)
        
        # ICC formula (simplified)
        if within_var + between_var > 0:
            icc = between_var / (between_var + within_var)
        else:
            icc = 0.0
        
        return {
            "icc": float(icc),
            "between_variance": float(between_var),
            "within_variance": float(within_var),
            "n_items": len(grouped)
        }
    
    @staticmethod
    def leave_one_out_stability(
        scores: list[DimensionScore],
        aggregation_fn: Any
    ) -> dict[str, float]:
        """Measure ranking stability via leave-one-out.
        
        Args:
            scores: All scores
            aggregation_fn: Function to aggregate scores into rankings
            
        Returns:
            Stability metrics
        """
        # Get unique judges
        judges = list(set(s.judge_id for s in scores))
        
        if len(judges) < 2:
            return {"stability": 1.0, "note": "Only one judge"}
        
        # Full ranking
        full_ranking = aggregation_fn(scores)
        full_order = sorted(full_ranking.items(), key=lambda x: x[1], reverse=True)
        full_model_order = [m for m, _ in full_order]
        
        # Leave-one-out rankings
        kendall_taus = []
        
        for leave_out_judge in judges:
            # Filter scores without this judge
            filtered = [s for s in scores if s.judge_id != leave_out_judge]
            
            if not filtered:
                continue
            
            # Compute ranking
            loo_ranking = aggregation_fn(filtered)
            loo_order = sorted(loo_ranking.items(), key=lambda x: x[1], reverse=True)
            loo_model_order = [m for m, _ in loo_order]
            
            # Compute Kendall's tau
            tau = MetaEvaluator._kendall_tau(full_model_order, loo_model_order)
            kendall_taus.append(tau)
        
        return {
            "mean_kendall_tau": float(np.mean(kendall_taus)) if kendall_taus else 0.0,
            "std_kendall_tau": float(np.std(kendall_taus)) if kendall_taus else 0.0,
            "n_judges": len(judges)
        }
    
    @staticmethod
    def _kendall_tau(order_a: list[str], order_b: list[str]) -> float:
        """Compute Kendall's tau correlation between two rankings."""
        # Find common elements
        common = set(order_a) & set(order_b)
        if len(common) < 2:
            return 0.0
        
        # Create rank mappings
        rank_a = {item: i for i, item in enumerate(order_a) if item in common}
        rank_b = {item: i for i, item in enumerate(order_b) if item in common}
        
        # Count concordant and discordant pairs
        concordant = 0
        discordant = 0
        
        items = list(common)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                item1, item2 = items[i], items[j]
                
                # Compare orderings
                order_a_agrees = (rank_a[item1] < rank_a[item2]) == (rank_b[item1] < rank_b[item2])
                
                if order_a_agrees:
                    concordant += 1
                else:
                    discordant += 1
        
        total_pairs = concordant + discordant
        if total_pairs == 0:
            return 0.0
        
        tau = (concordant - discordant) / total_pairs
        return tau
    
    @staticmethod
    def calibration_curve_data(
        scores: list[DimensionScore],
        dialogues: list[Dialogue],
        n_bins: int = 5
    ) -> dict[str, Any]:
        """Generate data for calibration curves.
        
        Compares predicted scores with reference scores.
        
        Args:
            scores: Judge scores
            dialogues: Dialogues with reference scores
            n_bins: Number of bins for calibration
            
        Returns:
            Calibration curve data
        """
        # Build reference lookup
        ref_lookup: dict[tuple[str, str], float] = {}
        for dialogue in dialogues:
            if dialogue.references and "reference_scores" in dialogue.references:
                for dim, ref_score in dialogue.references["reference_scores"].items():
                    ref_lookup[(dialogue.conv_id, dim)] = ref_score
        
        # Collect predictions and references
        predictions = []
        references = []
        
        for score in scores:
            if score.abstained or score.raw_score is None:
                continue
            
            key = (score.conv_id, score.dimension)
            if key in ref_lookup:
                predictions.append(score.raw_score)
                references.append(ref_lookup[key])
        
        if len(predictions) < n_bins:
            return {"bins": [], "note": "Insufficient data"}
        
        # Bin predictions
        predictions_arr = np.array(predictions)
        references_arr = np.array(references)
        
        bins = np.linspace(1, 5, n_bins + 1)
        bin_data = []
        
        for i in range(n_bins):
            bin_mask = (predictions_arr >= bins[i]) & (predictions_arr < bins[i + 1])
            if i == n_bins - 1:  # Include upper bound in last bin
                bin_mask = (predictions_arr >= bins[i]) & (predictions_arr <= bins[i + 1])
            
            if np.sum(bin_mask) > 0:
                bin_predictions = predictions_arr[bin_mask]
                bin_references = references_arr[bin_mask]
                
                bin_data.append({
                    "bin_center": float((bins[i] + bins[i + 1]) / 2),
                    "mean_prediction": float(np.mean(bin_predictions)),
                    "mean_reference": float(np.mean(bin_references)),
                    "count": int(np.sum(bin_mask))
                })
        
        return {
            "bins": bin_data,
            "n_total": len(predictions),
            "overall_mae": float(np.mean(np.abs(predictions_arr - references_arr)))
        }

