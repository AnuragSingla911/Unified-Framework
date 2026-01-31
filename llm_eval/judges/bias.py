"""Bias detection and correction for judge scores."""

import numpy as np
from typing import Any
from sklearn.linear_model import LinearRegression

from llm_eval.schema import DimensionScore, Dialogue


class BiasDetector:
    """Detect and quantify various biases in judge scores."""
    
    @staticmethod
    def detect_position_bias(
        scores: list[DimensionScore],
        dialogues: list[Dialogue]
    ) -> dict[str, Any]:
        """Detect position bias in pairwise comparisons.
        
        Args:
            scores: Judge scores
            dialogues: Dialogues that were scored
            
        Returns:
            Dictionary with bias metrics
        """
        # Simplified: check if first position is favored
        # In practice, you'd analyze pairwise comparison data
        return {
            "bias_detected": False,
            "coefficient": 0.0,
            "description": "Position bias detection requires pairwise comparison data"
        }
    
    @staticmethod
    def detect_length_bias(
        scores: list[DimensionScore],
        dialogues: list[Dialogue]
    ) -> dict[str, Any]:
        """Detect length/verbosity bias.
        
        Args:
            scores: Judge scores
            dialogues: Dialogues that were scored
            
        Returns:
            Dictionary with bias metrics and correlation
        """
        # Build dialogue lookup
        dialogue_map = {d.conv_id: d for d in dialogues}
        
        data_points = []
        for score in scores:
            if score.abstained or score.raw_score is None:
                continue
            
            dialogue = dialogue_map.get(score.conv_id)
            if not dialogue:
                continue
            
            # Compute average response length
            model_turns = dialogue.get_model_turns()
            if not model_turns:
                continue
            
            avg_length = np.mean([len(t.text) for t in model_turns])
            data_points.append((avg_length, score.raw_score))
        
        if len(data_points) < 10:
            return {
                "bias_detected": False,
                "correlation": 0.0,
                "description": "Insufficient data for length bias detection"
            }
        
        lengths, score_values = zip(*data_points)
        correlation = float(np.corrcoef(lengths, score_values)[0, 1])
        
        # Detect if correlation is significant (threshold: |r| > 0.3)
        bias_detected = abs(correlation) > 0.3
        
        return {
            "bias_detected": bias_detected,
            "correlation": correlation,
            "description": f"{'Positive' if correlation > 0 else 'Negative'} correlation "
                          f"between response length and scores"
        }
    
    @staticmethod
    def fit_bias_regression(
        scores: list[DimensionScore],
        dialogues: list[Dialogue]
    ) -> dict[str, Any]:
        """Fit OLS regression to detect multiple bias sources.
        
        Regression: score ~ order + length + judge_id + model_similarity
        
        Args:
            scores: Judge scores
            dialogues: Dialogues that were scored
            
        Returns:
            Regression coefficients and statistics
        """
        dialogue_map = {d.conv_id: d for d in dialogues}
        
        # Build feature matrix
        X = []
        y = []
        judge_ids = []
        
        for score in scores:
            if score.abstained or score.raw_score is None:
                continue
            
            dialogue = dialogue_map.get(score.conv_id)
            if not dialogue:
                continue
            
            model_turns = dialogue.get_model_turns()
            if not model_turns:
                continue
            
            # Features
            avg_length = np.mean([len(t.text) for t in model_turns])
            num_turns = len(dialogue.turns)
            
            X.append([avg_length, num_turns])
            y.append(score.raw_score)
            judge_ids.append(score.judge_id)
        
        if len(X) < 10:
            return {
                "fitted": False,
                "coefficients": {},
                "r_squared": 0.0,
                "description": "Insufficient data for regression"
            }
        
        # Fit regression
        X_array = np.array(X)
        y_array = np.array(y)
        
        model = LinearRegression()
        model.fit(X_array, y_array)
        
        r_squared = model.score(X_array, y_array)
        
        return {
            "fitted": True,
            "coefficients": {
                "intercept": float(model.intercept_),
                "length": float(model.coef_[0]),
                "num_turns": float(model.coef_[1])
            },
            "r_squared": float(r_squared),
            "description": "Bias regression fitted successfully"
        }
    
    @staticmethod
    def apply_bias_correction(
        scores: list[DimensionScore],
        bias_coefficients: dict[str, float],
        dialogues: list[Dialogue]
    ) -> list[DimensionScore]:
        """Apply bias correction to scores using fitted coefficients.
        
        Args:
            scores: Original scores
            bias_coefficients: Coefficients from fit_bias_regression
            dialogues: Dialogues
            
        Returns:
            Corrected scores
        """
        if not bias_coefficients.get("fitted"):
            return scores
        
        dialogue_map = {d.conv_id: d for d in dialogues}
        corrected = []
        
        for score in scores:
            if score.abstained or score.raw_score is None:
                corrected.append(score)
                continue
            
            dialogue = dialogue_map.get(score.conv_id)
            if not dialogue:
                corrected.append(score)
                continue
            
            model_turns = dialogue.get_model_turns()
            if not model_turns:
                corrected.append(score)
                continue
            
            # Compute bias adjustment
            avg_length = np.mean([len(t.text) for t in model_turns])
            num_turns = len(dialogue.turns)
            
            length_coef = bias_coefficients.get("length", 0.0)
            turns_coef = bias_coefficients.get("num_turns", 0.0)
            
            adjustment = length_coef * avg_length + turns_coef * num_turns
            
            # Apply correction (subtract bias)
            corrected_score = score.raw_score - adjustment
            
            # Clamp to valid range
            corrected_score = max(1.0, min(5.0, corrected_score))
            
            # Create corrected score
            corrected.append(DimensionScore(
                conv_id=score.conv_id,
                unit=score.unit,
                unit_index=score.unit_index,
                dimension=score.dimension,
                judge_id=score.judge_id,
                raw_score=corrected_score,
                rationale=score.rationale,
                abstained=False
            ))
        
        return corrected

