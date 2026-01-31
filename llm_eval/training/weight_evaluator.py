"""Evaluate learned weights on test set."""

import numpy as np
import json
from pathlib import Path
from typing import Any
from sklearn.metrics import (
    roc_auc_score, 
    brier_score_loss, 
    accuracy_score,
    f1_score,
    confusion_matrix
)
from scipy.stats import pearsonr
from rich.console import Console
from rich.table import Table


class WeightEvaluator:
    """Evaluate learned weights on test set with bias diagnostics."""
    
    DIMENSIONS = [
        "relevance",
        "coherence",
        "instruction",
        "factuality",
        "safety",
        "persona_tone",
        "helpfulness",
        "efficiency"
    ]
    
    def __init__(self, console: Console | None = None):
        """Initialize evaluator.
        
        Args:
            console: Rich console for output
        """
        self.console = console or Console()
    
    def evaluate_weights(
        self,
        weights: dict[str, float],
        X_test: np.ndarray,
        y_test: np.ndarray,
        metadata_test: list[dict[str, Any]] | None = None,
        method_name: str = "learned"
    ) -> dict[str, Any]:
        """Evaluate weights on test set.
        
        Args:
            weights: Dictionary of dimension weights
            X_test: Test features (N x D)
            y_test: Test labels (N,)
            metadata_test: Optional metadata for bias checks
            method_name: Name of the method (for reporting)
        
        Returns:
            Dictionary with evaluation results
        """
        self.console.print(f"\n[bold cyan]═══ Evaluating: {method_name} ═══[/bold cyan]")
        
        # Convert weights to array
        weight_vec = np.array([weights[dim] for dim in self.DIMENSIONS])
        
        # Compute margins
        margins = X_test @ weight_vec
        
        # Normalize margins: remove skew and standardize
        margins = margins - margins.mean()  # center (remove skew)
        margin_std = margins.std()
        if margin_std > 1e-10:  # Avoid division by zero
            margins = margins / margin_std  # standardize
        
        # Probabilities
        probs = 1 / (1 + np.exp(-margins))
        
        # Predictions
        preds = (probs >= 0.5).astype(int)
        
        # Compute metrics
        metrics = {
            "auc": float(roc_auc_score(y_test, margins)),
            "brier": float(brier_score_loss(y_test, probs)),
            "accuracy": float(accuracy_score(y_test, preds)),
            "f1_macro": float(f1_score(y_test, preds, average='macro')),
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_test, preds)
        metrics["confusion_matrix"] = cm.tolist()
        
        # Per-dimension contributions
        dimension_contributions = self._compute_dimension_contributions(
            X_test, weight_vec
        )
        
        # Bias diagnostics
        bias_diagnostics = self._compute_bias_diagnostics(
            margins, y_test, metadata_test
        )
        
        # Extract sample-level results with rationales for explainability
        sample_results = self._extract_sample_results(
            X_test, y_test, margins, metadata_test, n_samples=min(10, len(X_test))
        )
        
        # Print summary
        self._print_summary(metrics, dimension_contributions, bias_diagnostics)
        
        return {
            "method": method_name,
            "weights": weights,
            "metrics": metrics,
            "dimension_contributions": dimension_contributions,
            "bias_diagnostics": bias_diagnostics,
            "sample_results": sample_results  # Include rationales for explainability
        }
    
    def _extract_sample_results(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        margins: np.ndarray,
        metadata_test: list[dict[str, Any]] | None,
        n_samples: int = 10
    ) -> list[dict[str, Any]]:
        """Extract sample-level results with rationales for explainability.
        
        Args:
            X_test: Test features
            y_test: Test labels
            margins: Computed margins
            metadata_test: Metadata including rationales
            n_samples: Number of samples to include
        
        Returns:
            List of sample results with rationales
        """
        if metadata_test is None or len(metadata_test) == 0:
            return []
        
        # Sample representative cases (mix of correct/incorrect predictions)
        import random
        random.seed(42)
        
        # Get predictions
        probs = 1 / (1 + np.exp(-margins))
        preds = (probs >= 0.5).astype(int)
        correct = (preds == y_test)
        
        # Sample indices
        correct_indices = [i for i in range(len(y_test)) if correct[i]]
        incorrect_indices = [i for i in range(len(y_test)) if not correct[i]]
        
        # Mix of correct and incorrect
        sample_indices = []
        if correct_indices:
            sample_indices.extend(random.sample(correct_indices, min(n_samples // 2, len(correct_indices))))
        if incorrect_indices:
            sample_indices.extend(random.sample(incorrect_indices, min(n_samples // 2, len(incorrect_indices))))
        
        # If we need more samples, fill from remaining
        remaining = n_samples - len(sample_indices)
        if remaining > 0:
            all_indices = list(range(len(y_test)))
            remaining_indices = [i for i in all_indices if i not in sample_indices]
            if remaining_indices:
                sample_indices.extend(random.sample(remaining_indices, min(remaining, len(remaining_indices))))
        
        # Extract sample results
        samples = []
        for idx in sample_indices[:n_samples]:
            meta = metadata_test[idx]
            samples.append({
                "question_id": meta.get("question_id", "unknown"),
                "model_a": meta.get("model_a", "unknown"),
                "model_b": meta.get("model_b", "unknown"),
                "winner": meta.get("winner", "unknown"),
                "true_label": float(y_test[idx]),
                "predicted_label": float(preds[idx]),
                "margin": float(margins[idx]),
                "probability": float(probs[idx]),
                "correct": bool(correct[idx]),
                # Rationales for explainability
                "rationales_a": meta.get("rationales_a", {}),
                "rationales_b": meta.get("rationales_b", {}),
                "scores_a": meta.get("scores_a", {}),
                "scores_b": meta.get("scores_b", {})
            })
        
        return samples
    
    def _compute_dimension_contributions(
        self,
        X_test: np.ndarray,
        weight_vec: np.ndarray
    ) -> dict[str, Any]:
        """Compute per-dimension contributions to margins.
        
        Returns:
            Dictionary with mean contribution per dimension
        """
        # Compute w ⊙ ΔS for each dimension
        weighted_deltas = X_test * weight_vec  # Broadcasting
        
        # Mean absolute contribution per dimension
        mean_contributions = np.abs(weighted_deltas).mean(axis=0)
        
        contributions = {
            dim: float(contrib)
            for dim, contrib in zip(self.DIMENSIONS, mean_contributions)
        }
        
        return contributions
    
    def _compute_bias_diagnostics(
        self,
        margins: np.ndarray,
        y_test: np.ndarray,
        metadata: list[dict[str, Any]] | None
    ) -> dict[str, Any]:
        """Compute bias diagnostics.
        
        Returns:
            Dictionary with bias metrics
        """
        diagnostics = {}
        
        if metadata is None or len(metadata) == 0:
            diagnostics["length_corr"] = 0.0
            diagnostics["position_corr"] = 0.0
            diagnostics["self_vendor_bias"] = 0.0
            diagnostics["note"] = "No metadata available"
            return diagnostics
        
        # Extract features from metadata
        length_diffs = np.array([m.get("length_diff", 0) for m in metadata])
        positions_a = np.array([m.get("position_a", 0) for m in metadata])
        
        # Length bias: correlation between margin and length difference
        # Positive correlation means: system favors the longer response
        if len(set(length_diffs)) > 1:  # Only if we have variation
            try:
                length_corr, _ = pearsonr(margins, length_diffs)
                diagnostics["length_corr"] = float(length_corr) if not np.isnan(length_corr) else 0.0
            except:
                diagnostics["length_corr"] = 0.0
        else:
            diagnostics["length_corr"] = 0.0
        
        # Position bias: Symmetry test (order invariance)
        # Compute normalized asymmetry based on margin distribution
        # For balanced dataset, margins should be symmetric around 0
        
        # Count winner balance (should be ~0.5 for fair dataset)
        winner_counts = {"model_a": 0, "model_b": 0, "tie": 0}
        for m in metadata:
            winner = m.get("winner", "tie")
            if winner in winner_counts:
                winner_counts[winner] += 1
        
        total = len(metadata)
        winner_balance = winner_counts["model_a"] / total if total > 0 else 0.5
        
        # Compute asymmetry score (normalized)
        # If winners are balanced (50/50) and margins are not symmetric, that's position bias
        mean_margin = float(np.mean(margins))
        std_margin = float(np.std(margins)) if len(margins) > 1 else 1.0
        
        # Expected mean margin if no position bias (proportional to winner imbalance)
        expected_mean = (winner_balance - 0.5) * 2  # Range: -1 to +1
        
        if std_margin > 0:
            # Normalized asymmetry: how much does mean deviate from expected
            position_asym = (mean_margin - expected_mean * std_margin) / std_margin
            diagnostics["position_corr"] = float(position_asym)
        else:
            diagnostics["position_corr"] = 0.0
        
        # Self-vendor bias: check if system favors same vendor models
        # Compare margins when vendors match vs don't match
        vendor_a = [m.get("vendor_a", "") for m in metadata]
        vendor_b = [m.get("vendor_b", "") for m in metadata]
        same_vendor = np.array([a == b and a != "" for a, b in zip(vendor_a, vendor_b)])
        
        if len(set(same_vendor)) > 1:  # Only if we have both cases
            try:
                vendor_corr, _ = pearsonr(margins, same_vendor.astype(float))
                diagnostics["self_vendor_bias"] = float(vendor_corr) if not np.isnan(vendor_corr) else 0.0
            except:
                diagnostics["self_vendor_bias"] = 0.0
        else:
            diagnostics["self_vendor_bias"] = 0.0
        
        return diagnostics
    
    def _print_summary(
        self,
        metrics: dict[str, Any],
        contributions: dict[str, float],
        bias_diagnostics: dict[str, Any]
    ) -> None:
        """Print evaluation summary."""
        # Metrics table
        table = Table(title="Test Set Metrics")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="yellow")
        
        table.add_row("AUC", f"{metrics['auc']:.4f}")
        table.add_row("Accuracy", f"{metrics['accuracy']:.4f}")
        table.add_row("Brier Score", f"{metrics['brier']:.4f}")
        table.add_row("F1 (Macro)", f"{metrics['f1_macro']:.4f}")
        
        self.console.print(table)
        
        # Dimension contributions
        self.console.print("\n[bold]Dimension Contributions (Mean |w·ΔS|):[/bold]")
        sorted_contrib = sorted(
            contributions.items(),
            key=lambda x: x[1],
            reverse=True
        )
        for dim, contrib in sorted_contrib:
            self.console.print(f"  {dim:15s}: {contrib:.4f}")
        
        # Bias diagnostics
        self.console.print("\n[bold]Bias Diagnostics:[/bold]")
        for key, value in bias_diagnostics.items():
            if isinstance(value, float):
                self.console.print(f"  {key}: {value:.4f}")
            else:
                self.console.print(f"  {key}: {value}")
    
    def compare_methods(
        self,
        results: list[dict[str, Any]]
    ) -> None:
        """Compare multiple weight learning methods.
        
        Args:
            results: List of evaluation results from evaluate_weights
        """
        self.console.print("\n[bold cyan]═══ Method Comparison ═══[/bold cyan]")
        
        table = Table()
        table.add_column("Method", style="cyan")
        table.add_column("AUC", style="yellow")
        table.add_column("Accuracy", style="yellow")
        table.add_column("Brier", style="yellow")
        table.add_column("F1", style="yellow")
        
        for result in results:
            metrics = result["metrics"]
            table.add_row(
                result["method"],
                f"{metrics['auc']:.4f}",
                f"{metrics['accuracy']:.4f}",
                f"{metrics['brier']:.4f}",
                f"{metrics['f1_macro']:.4f}"
            )
        
        self.console.print(table)
        
        # Find best using hierarchical comparison: AUC -> F1 -> Accuracy -> Brier
        def compare_metrics(result: dict[str, Any]) -> tuple[float, float, float, float]:
            """Return tuple for hierarchical comparison: (AUC, F1, Accuracy, -Brier).
            
            Note: Brier is negated because lower is better (we want to maximize).
            """
            m = result["metrics"]
            return (
                m['auc'],           # Higher is better
                m['f1_macro'],      # Higher is better
                m['accuracy'],      # Higher is better
                -m['brier']         # Lower is better, so negate
            )
        
        best = max(results, key=compare_metrics)
        self.console.print(
            f"\n[bold green]Best method: {best['method']} "
            f"(AUC: {best['metrics']['auc']:.4f}, "
            f"F1: {best['metrics']['f1_macro']:.4f}, "
            f"Accuracy: {best['metrics']['accuracy']:.4f}, "
            f"Brier: {best['metrics']['brier']:.4f})[/bold green]"
        )
    
    def save_evaluation(
        self,
        results: dict[str, Any] | list[dict[str, Any]],
        output_file: Path | str
    ) -> None:
        """Save evaluation results to file.
        
        Args:
            results: Evaluation results (single or list)
            output_file: Path to save JSON
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.console.print(f"\n[green]Evaluation saved to: {output_path}[/green]")

