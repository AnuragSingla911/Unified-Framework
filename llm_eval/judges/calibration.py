"""Judge calibration using JudgeBench."""

import asyncio
from typing import Any
import numpy as np
from collections import defaultdict

from llm_eval.schema import Dialogue, DimensionScore, JudgeProfile
from llm_eval.judges.base import BaseJudge


class JudgeCalibrator:
    """Calibrate judges using ground truth data from JudgeBench."""
    
    def __init__(self, accuracy_threshold: float = 0.5, max_concurrent: int = 5):
        """Initialize calibrator.
        
        Args:
            accuracy_threshold: Minimum accuracy to pass calibration
        """
        self.accuracy_threshold = accuracy_threshold
        self.max_concurrent = max(1, max_concurrent)
    
    async def calibrate_judge(
        self,
        judge: BaseJudge,
        calibration_dialogues: list[Dialogue],
        dimensions: list[str]
    ) -> JudgeProfile:
        """Calibrate a single judge against ground truth.
        
        Args:
            judge: Judge to calibrate
            calibration_dialogues: Dialogues with reference scores
            dimensions: Dimensions to evaluate
            
        Returns:
            JudgeProfile with calibration metrics
        """
        all_scores: list[DimensionScore] = []
        
        semaphore = asyncio.Semaphore(10)

        async def score_dialogue(dialogue: Dialogue, dimension: str) -> DimensionScore:
            rubric_text = f"Evaluate the {dimension} of the conversation"
            async with semaphore:
                try:
                    return await judge.score_dimension(
                        dialogue=dialogue,
                        dimension=dimension,
                        rubric=rubric_text
                    )
                except Exception as e:
                    return DimensionScore(
                        conv_id=dialogue.conv_id,
                        unit="conversation",
                        dimension=dimension,
                        judge_id=judge.judge_id,
                        raw_score=None,
                        rationale=f"Error: {str(e)[:100]}",
                        abstained=True
                    )

        tasks = [
            asyncio.create_task(score_dialogue(dialogue, dimension))
            for dialogue in calibration_dialogues
            for dimension in dimensions
        ]

        all_scores.extend(await asyncio.gather(*tasks))
        
        # Compute metrics
        accuracy = self._compute_accuracy(calibration_dialogues, all_scores)
        position_bias = self._compute_position_bias(all_scores)
        verbosity_bias = self._compute_verbosity_bias(calibration_dialogues, all_scores)
        self_preference = self._compute_self_preference(calibration_dialogues, all_scores, judge.judge_id)
        
        # Compute score statistics
        valid_scores = [s.raw_score for s in all_scores if s.raw_score is not None]
        mean_score = float(np.mean(valid_scores)) if valid_scores else 3.0
        std_score = float(np.std(valid_scores)) if valid_scores else 1.0
        
        # Abstention rate
        abstention_rate = sum(1 for s in all_scores if s.abstained) / len(all_scores)
        
        # Pass/fail calibration
        passed = accuracy >= self.accuracy_threshold
        
        return JudgeProfile(
            judge_id=judge.judge_id,
            accuracy=accuracy,
            position_bias=position_bias,
            verbosity_bias=verbosity_bias,
            self_preference=self_preference,
            mean_score=mean_score,
            std_score=std_score,
            abstention_rate=abstention_rate,
            passed_calibration=passed
        )

    async def calibrate_judge_per_dimensions(
        self,
        judge: BaseJudge,
        calibration_dialogues: list[Dialogue],
        dimensions: list[str],
        dimension_configs: list[Any] | None = None
    ) -> dict[str, dict]:
        """Calibrate a single judge against ground truth per dimension.
        
        Args:
            judge: Judge to calibrate
            calibration_dialogues: Dialogues with reference scores
            dimensions: Dimensions to evaluate
            dimension_configs: Optional config objects for proper rubrics
            
        Returns:
            Dictionary mapping dimension to calibration metrics
        """
        all_scores: list[DimensionScore] = []
        
        # Build rubric lookup from configs if available
        from llm_eval.judges.prompt_builder import DimensionRubric
        rubrics = {}
        if dimension_configs:
            for d in dimension_configs:
                rubrics[d.name] = DimensionRubric(
                    dimension=d.name,
                    description=d.description,
                    criteria=d.criteria,
                    scale=d.scale,
                    few_shot_examples=d.few_shot_examples
                )
        
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def score_dialogue(dialogue: Dialogue, dimension: str) -> DimensionScore:
            rubric = rubrics.get(dimension, f"Evaluate the {dimension} of the conversation")
            async with semaphore:
                try:
                    return await judge.score_dimension(
                        dialogue=dialogue,
                        dimension=dimension,
                        rubric=rubric
                    )
                except Exception as e:
                    return DimensionScore(
                        conv_id=dialogue.conv_id,
                        unit="conversation",
                        dimension=dimension,
                        judge_id=judge.judge_id,
                        raw_score=None,
                        rationale=f"Error: {str(e)[:100]}",
                        abstained=True
                    )

        tasks = [
            asyncio.create_task(score_dialogue(dialogue, dimension))
            for dialogue in calibration_dialogues
            for dimension in dimensions
        ]

        all_scores.extend(await asyncio.gather(*tasks))
        
        # Compute metrics per dimension
        per_dimension: dict[str, dict] = {}
        for dim in dimensions:
            dim_scores = [s for s in all_scores if s.dimension == dim]
            if not dim_scores:
                per_dimension[dim] = {
                    "accuracy": 0.0,
                    "position_bias": 0.0,
                    "verbosity_bias": 0.0,
                    "self_preference": 0.0,
                    "mean_score": 3.0,
                    "std_score": 1.0,
                    "abstention_rate": 1.0,
                    "passed_calibration": False
                }
                continue
                
            accuracy = self._compute_accuracy(calibration_dialogues, dim_scores)
            position_bias = self._compute_position_bias(dim_scores)
            verbosity_bias = self._compute_verbosity_bias(calibration_dialogues, dim_scores)
            self_preference = self._compute_self_preference(calibration_dialogues, dim_scores, judge.judge_id)
            
            # Compute score statistics
            valid_scores = [s.raw_score for s in dim_scores if s.raw_score is not None]
            mean_score = float(np.mean(valid_scores)) if valid_scores else 3.0
            std_score = float(np.std(valid_scores)) if valid_scores else 1.0
            
            # Abstention rate
            abstention_rate = sum(1 for s in dim_scores if s.abstained) / len(dim_scores)
            
            # Pass/fail calibration
            passed = accuracy >= self.accuracy_threshold

            per_dimension[dim] = {
                "accuracy": accuracy,
                "position_bias": position_bias,
                "verbosity_bias": verbosity_bias,
                "self_preference": self_preference,
                "mean_score": mean_score,
                "std_score": std_score,
                "abstention_rate": abstention_rate,
                "passed_calibration": passed
            }
        
        return per_dimension
    
    def _normalize_dimension_name(self, dim_name: str) -> str:
        """Normalize dimension names to match schema.
        
        Maps common variations to standard dimension names.
        """
        # Map common variations to our standard dimension names
        mapping = {
            "instruction_following": "instruction",
            "instruction-following": "instruction",
            "persona": "persona_tone",
            "persona-tone": "persona_tone",
        }
        normalized = mapping.get(dim_name.lower(), dim_name.lower())
        # Direct match if already normalized
        return normalized
    
    def _compute_accuracy(
        self,
        dialogues: list[Dialogue],
        scores: list[DimensionScore]
    ) -> float:
        """Compute factual correctness accuracy.
        
        Args:
            dialogues: Dialogues with reference scores
            scores: Judge scores
            
        Returns:
            Accuracy (0-1)
        """
        correct = 0
        total = 0
        
        # Build reference lookup with normalized dimension names
        ref_lookup: dict[tuple[str, str], float] = {}
        for dialogue in dialogues:
            if dialogue.references and "reference_scores" in dialogue.references:
                for dim, ref_score in dialogue.references["reference_scores"].items():
                    normalized_dim = self._normalize_dimension_name(dim)
                    ref_lookup[(dialogue.conv_id, normalized_dim)] = ref_score
        
        # Compare with normalized dimension names
        for score in scores:
            if score.abstained or score.raw_score is None:
                continue
            
            # Try both original and normalized dimension name
            key = (score.conv_id, score.dimension)
            normalized_key = (score.conv_id, self._normalize_dimension_name(score.dimension))
            
            # Check both original and normalized keys
            ref_score = None
            if key in ref_lookup:
                ref_score = ref_lookup[key]
            elif normalized_key in ref_lookup:
                ref_score = ref_lookup[normalized_key]
            
            if ref_score is not None:
                # Consider within ±1 as correct
                if abs(score.raw_score - ref_score) <= 1.0:
                    correct += 1
                total += 1
        
        return correct / total if total > 0 else 0.0
    
    def _compute_position_bias(self, scores: list[DimensionScore]) -> float:
        """Compute position bias coefficient.
        
        Args:
            scores: Judge scores
            
        Returns:
            Position bias coefficient
        """
        # Position bias measures if scores systematically vary by turn position
        # This is a simplified placeholder - in practice you'd correlate with position
        return 0.0
    
    def _compute_verbosity_bias(
        self,
        dialogues: list[Dialogue],
        scores: list[DimensionScore]
    ) -> float:
        """Compute verbosity bias coefficient.
        
        Args:
            dialogues: Dialogues
            scores: Judge scores
            
        Returns:
            Verbosity bias coefficient
        """
        # Compute correlation between response length and score
        data_points = []
        
        for dialogue in dialogues:
            # Get average model response length
            model_turns = dialogue.get_model_turns()
            if not model_turns:
                continue
            avg_length = np.mean([len(t.text) for t in model_turns])
            
            # Get scores for this dialogue
            dialogue_scores = [s for s in scores if s.conv_id == dialogue.conv_id]
            for score in dialogue_scores:
                if score.raw_score is not None:
                    data_points.append((avg_length, score.raw_score))
        
        if len(data_points) < 2:
            return 0.0
        
        lengths, score_values = zip(*data_points)
        
        # Check for variance before computing correlation
        if np.std(lengths) == 0 or np.std(score_values) == 0:
            return 0.0
        
        correlation = float(np.corrcoef(lengths, score_values)[0, 1])
        return correlation if not np.isnan(correlation) else 0.0
    
    def _compute_self_preference(
        self,
        dialogues: list[Dialogue],
        scores: list[DimensionScore],
        judge_id: str
    ) -> float:
        """Compute self-preference bias.
        
        Args:
            dialogues: Dialogues
            scores: Judge scores
            judge_id: Judge identifier
            
        Returns:
            Self-preference coefficient
        """
        # Check if judge rates its own outputs higher
        # This requires knowing which model generated each response
        # Simplified placeholder
        
        self_scores = []
        other_scores = []
        
        for dialogue in dialogues:
            if not dialogue.references:
                continue
            
            model = dialogue.references.get("model", "")
            is_self = judge_id.lower() in model.lower()
            
            dialogue_scores = [
                s.raw_score for s in scores 
                if s.conv_id == dialogue.conv_id and s.raw_score is not None
            ]
            
            if is_self:
                self_scores.extend(dialogue_scores)
            else:
                other_scores.extend(dialogue_scores)
        
        if not self_scores or not other_scores:
            return 0.0
        
        # Difference in means
        self_mean = np.mean(self_scores)
        other_mean = np.mean(other_scores)
        return float(self_mean - other_mean)

