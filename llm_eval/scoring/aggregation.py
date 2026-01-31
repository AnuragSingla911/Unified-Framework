"""Composite score aggregation methods."""

import numpy as np
from typing import Literal, Any, Optional
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

from llm_eval.schema import AggregatedScore


class CompositeAggregator:
    """Aggregate dimension scores into composite scores."""
    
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
    
    def __init__(
        self,
        method: Literal["equal", "pca", "human_regression", "ahp"] = "equal",
        weights: Optional[dict[str, float]] = None
    ):
        """Initialize aggregator.
        
        Args:
            method: Aggregation method
                - "equal": Uniform weights
                - "pca": PCA-based weights
                - "human_regression": Learned from human labels
                - "ahp": Analytic Hierarchy Process (manual weights)
            weights: Manual weights for AHP method
        """
        self.method = method
        self.weights = weights or {}
        self.fitted_weights: dict[str, float] = {}
    
    def fit(
        self,
        dimension_scores: dict[str, dict[str, float]],
        human_labels: Optional[dict[str, float]] = None
    ) -> None:
        """Fit aggregation weights.
        
        Args:
            dimension_scores: Dict mapping model_id -> {dimension: score}
            human_labels: Optional human preference scores for regression
        """
        if self.method == "equal":
            # Equal weights
            n_dims = len(self.DIMENSIONS)
            for dim in self.DIMENSIONS:
                self.fitted_weights[dim] = 1.0 / n_dims
        
        elif self.method == "pca":
            # PCA-based weights from first component
            self._fit_pca(dimension_scores)
        
        elif self.method == "human_regression":
            # Learn weights from human labels
            if human_labels is None:
                raise ValueError("human_labels required for human_regression method")
            self._fit_regression(dimension_scores, human_labels)
        
        elif self.method == "ahp":
            # Use provided weights
            if not self.weights:
                raise ValueError("weights required for ahp method")
            # Normalize weights
            total = sum(self.weights.values())
            for dim, weight in self.weights.items():
                self.fitted_weights[dim] = weight / total
    
    def _fit_pca(self, dimension_scores: dict[str, dict[str, float]]) -> None:
        """Fit PCA to extract principal component weights."""
        # Build matrix: rows=models, cols=dimensions
        model_ids = list(dimension_scores.keys())
        X = []
        
        for model_id in model_ids:
            scores_dict = dimension_scores[model_id]
            row = [scores_dict.get(dim, 3.0) for dim in self.DIMENSIONS]
            X.append(row)
        
        X_array = np.array(X)
        
        # Fit PCA
        pca = PCA(n_components=1)
        pca.fit(X_array)
        
        # First component loadings as weights
        loadings = pca.components_[0]
        
        # Normalize to positive weights
        loadings = np.abs(loadings)
        loadings = loadings / loadings.sum()
        
        for i, dim in enumerate(self.DIMENSIONS):
            self.fitted_weights[dim] = float(loadings[i])
    
    def _fit_regression(
        self,
        dimension_scores: dict[str, dict[str, float]],
        human_labels: dict[str, float]
    ) -> None:
        """Fit linear regression to learn weights from human labels."""
        model_ids = [m for m in dimension_scores.keys() if m in human_labels]
        
        X = []
        y = []
        
        for model_id in model_ids:
            scores_dict = dimension_scores[model_id]
            row = [scores_dict.get(dim, 3.0) for dim in self.DIMENSIONS]
            X.append(row)
            y.append(human_labels[model_id])
        
        if len(X) < 2:
            # Fallback to equal weights
            n_dims = len(self.DIMENSIONS)
            for dim in self.DIMENSIONS:
                self.fitted_weights[dim] = 1.0 / n_dims
            return
        
        X_array = np.array(X)
        y_array = np.array(y)
        
        # Fit regression
        model = LinearRegression(positive=True)  # Enforce positive weights
        model.fit(X_array, y_array)
        
        # Extract and normalize weights
        weights = model.coef_
        weights = np.abs(weights)  # Ensure positive
        weights = weights / weights.sum()  # Normalize
        
        for i, dim in enumerate(self.DIMENSIONS):
            self.fitted_weights[dim] = float(weights[i])
    
    def aggregate(
        self,
        dimension_scores: dict[str, dict[str, float]]
    ) -> list[AggregatedScore]:
        """Aggregate dimension scores into composite scores.
        
        Args:
            dimension_scores: Dict mapping model_id -> {dimension: score}
            
        Returns:
            List of AggregatedScore objects with rankings
        """
        if not self.fitted_weights:
            raise ValueError("Must call fit() before aggregate()")
        
        # Compute composite scores
        composite_scores = {}
        
        for model_id, scores_dict in dimension_scores.items():
            composite = 0.0
            for dim in self.DIMENSIONS:
                score = scores_dict.get(dim, 3.0)  # Default to 3 if missing
                weight = self.fitted_weights.get(dim, 0.0)
                composite += score * weight
            
            composite_scores[model_id] = composite
        
        # Rank models
        ranked = sorted(
            composite_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Build AggregatedScore objects
        results = []
        for rank, (model_id, composite_score) in enumerate(ranked, 1):
            results.append(AggregatedScore(
                model_id=model_id,
                composite_score=composite_score,
                dimension_scores=dimension_scores[model_id],
                rank=rank,
                method=self.method
            ))
        
        return results
    
    def get_weights(self) -> dict[str, float]:
        """Get fitted weights.
        
        Returns:
            Dictionary of dimension weights
        """
        return self.fitted_weights.copy()

