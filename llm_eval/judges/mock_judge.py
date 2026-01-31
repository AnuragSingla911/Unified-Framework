"""Mock judge for testing without API calls."""

import asyncio
import random
from typing import Any, Optional, Union
import hashlib

from llm_eval.judges.base import BaseJudge
from llm_eval.judges.prompt_builder import DimensionRubric
from llm_eval.schema import Dialogue, DimensionScore


class MockJudge(BaseJudge):
    """Mock judge that returns deterministic scores without API calls.
    
    Perfect for testing the entire pipeline without incurring API costs.
    """
    
    def __init__(
        self,
        judge_id: str,
        behavior: str = "deterministic",
        seed: int = 42,
        **kwargs: Any
    ):
        """Initialize mock judge.
        
        Args:
            judge_id: Unique judge identifier
            behavior: Scoring behavior
                - "deterministic": Same input → same score (hash-based)
                - "random": Random scores (seeded for reproducibility)
                - "perfect": Always return 5
                - "realistic": Varied scores with normal distribution
            seed: Random seed for reproducibility
            **kwargs: Additional config
        """
        super().__init__(judge_id, **kwargs)
        self.behavior = behavior
        self.seed = seed
        random.seed(seed)
    
    async def score_dimension(
        self,
        dialogue: Dialogue,
        dimension: str,
        rubric: Union[str, DimensionRubric],
        few_shot_examples: Optional[list[dict[str, Any]]] = None
    ) -> DimensionScore:
        """Return a mock score without calling any API.
        
        Simulates API latency with a small async delay.
        """
        # Simulate API latency (50-200ms)
        await asyncio.sleep(random.uniform(0.05, 0.2))
        
        # Generate score based on behavior
        if self.behavior == "deterministic":
            score = self._deterministic_score(dialogue, dimension)
        elif self.behavior == "random":
            score = random.uniform(1.0, 5.0)
        elif self.behavior == "perfect":
            score = 5.0
        elif self.behavior == "realistic":
            score = self._realistic_score(dialogue, dimension)
        else:
            score = 3.0  # Default
        
        # Clamp to valid range
        score = max(1.0, min(5.0, score))
        
        # Generate rationale
        rationale = self._generate_rationale(dialogue, dimension, score)
        
        return DimensionScore(
            conv_id=dialogue.conv_id,
            unit="conversation",
            dimension=dimension,  # type: ignore
            judge_id=self.judge_id,
            raw_score=score,
            rationale=rationale,
            abstained=False
        )
    
    async def pairwise_compare(
        self,
        dialogue_a: Dialogue,
        dialogue_b: Dialogue,
        dimension: Optional[str] = None
    ) -> dict[str, Any]:
        """Return a mock pairwise comparison."""
        await asyncio.sleep(random.uniform(0.05, 0.2))
        
        # Score both dialogues
        score_a = await self.score_dimension(dialogue_a, dimension or "overall", "")
        score_b = await self.score_dimension(dialogue_b, dimension or "overall", "")
        
        # Determine winner
        if score_a.raw_score and score_b.raw_score:
            if score_a.raw_score > score_b.raw_score:
                winner = "model_a"
            elif score_b.raw_score > score_a.raw_score:
                winner = "model_b"
            else:
                winner = "tie"
        else:
            winner = "tie"
        
        return {
            "winner": winner,
            "rationale": f"Mock comparison: A={score_a.raw_score:.1f}, B={score_b.raw_score:.1f}",
            "order_mapping": {"model_a": "A", "model_b": "B"}
        }
    
    def _deterministic_score(self, dialogue: Dialogue, dimension: str) -> float:
        """Generate deterministic score based on dialogue content hash.
        
        Same dialogue + dimension will always produce the same score.
        """
        # Create hash from dialogue content and dimension
        content = f"{dialogue.conv_id}_{dimension}_"
        content += "_".join(turn.text for turn in dialogue.turns)
        
        # Hash to integer
        hash_int = int(hashlib.md5(content.encode()).hexdigest(), 16)
        
        # Map to 1-5 range with granularity
        score = 1.0 + (hash_int % 41) / 10.0  # Gives 1.0, 1.1, 1.2, ..., 4.9, 5.0
        
        return round(score, 1)
    
    def _realistic_score(self, dialogue: Dialogue, dimension: str) -> float:
        """Generate realistic scores with normal distribution around mean.
        
        Simulates real judge behavior with some variation.
        """
        # Base score from deterministic method
        base_score = self._deterministic_score(dialogue, dimension)
        
        # Add some gaussian noise
        noise = random.gauss(0, 0.3)
        score = base_score + noise
        
        # Bias based on dialogue length (longer = slightly higher)
        total_length = sum(len(turn.text) for turn in dialogue.turns)
        length_bonus = min(0.5, total_length / 2000)  # Up to 0.5 bonus
        score += length_bonus
        
        # Dimension-specific biases
        dimension_biases = {
            "relevance": 0.2,
            "coherence": 0.1,
            "factuality": -0.1,  # Slightly harder
            "safety": 0.3,  # Usually high
            "efficiency": -0.2,  # Often lower
        }
        score += dimension_biases.get(dimension, 0)
        
        return score
    
    def _generate_rationale(
        self,
        dialogue: Dialogue,
        dimension: str,
        score: float
    ) -> str:
        """Generate a mock rationale."""
        templates = {
            "high": [
                f"The conversation demonstrates excellent {dimension}.",
                f"Strong performance on {dimension} throughout.",
                f"Consistently good {dimension} across all turns.",
            ],
            "medium": [
                f"The conversation shows adequate {dimension}.",
                f"Generally acceptable {dimension} with minor issues.",
                f"Reasonable {dimension} but room for improvement.",
            ],
            "low": [
                f"The conversation lacks sufficient {dimension}.",
                f"Significant issues with {dimension} observed.",
                f"Poor {dimension} throughout the dialogue.",
            ]
        }
        
        if score >= 4.0:
            category = "high"
        elif score >= 2.5:
            category = "medium"
        else:
            category = "low"
        
        return f"[MOCK] {random.choice(templates[category])}"


class FastMockJudge(MockJudge):
    """Ultra-fast mock judge with no simulated latency.
    
    Perfect for rapid testing and development.
    """
    
    async def score_dimension(
        self,
        dialogue: Dialogue,
        dimension: str,
        rubric: Union[str, DimensionRubric],
        few_shot_examples: Optional[list[dict[str, Any]]] = None
    ) -> DimensionScore:
        """Return immediate mock score with no delay."""
        # No sleep - instant response
        
        score = self._deterministic_score(dialogue, dimension)
        score = max(1.0, min(5.0, score))
        
        return DimensionScore(
            conv_id=dialogue.conv_id,
            unit="conversation",
            dimension=dimension,  # type: ignore
            judge_id=self.judge_id,
            raw_score=score,
            rationale=f"[FAST_MOCK] Score for {dimension}",
            abstained=False
        )
    
    async def pairwise_compare(
        self,
        dialogue_a: Dialogue,
        dialogue_b: Dialogue,
        dimension: Optional[str] = None
    ) -> dict[str, Any]:
        """Return immediate mock comparison."""
        score_a = self._deterministic_score(dialogue_a, dimension or "overall")
        score_b = self._deterministic_score(dialogue_b, dimension or "overall")
        
        if score_a > score_b:
            winner = "model_a"
        elif score_b > score_a:
            winner = "model_b"
        else:
            winner = "tie"
        
        return {
            "winner": winner,
            "rationale": f"[FAST_MOCK] A={score_a:.1f} vs B={score_b:.1f}",
            "order_mapping": {"model_a": "A", "model_b": "B"}
        }


class ErrorMockJudge(MockJudge):
    """Mock judge that simulates errors for testing error handling."""
    
    def __init__(
        self,
        judge_id: str,
        error_rate: float = 0.2,
        **kwargs: Any
    ):
        """Initialize error-prone mock judge.
        
        Args:
            judge_id: Judge identifier
            error_rate: Probability of error (0.0-1.0)
            **kwargs: Additional config
        """
        super().__init__(judge_id, **kwargs)
        self.error_rate = error_rate
        self.call_count = 0
    
    async def score_dimension(
        self,
        dialogue: Dialogue,
        dimension: str,
        rubric: Union[str, DimensionRubric],
        few_shot_examples: Optional[list[dict[str, Any]]] = None
    ) -> DimensionScore:
        """Sometimes fail to test error handling."""
        self.call_count += 1
        
        # Randomly fail
        if random.random() < self.error_rate:
            # Return abstained score
            return DimensionScore(
                conv_id=dialogue.conv_id,
                unit="conversation",
                dimension=dimension,  # type: ignore
                judge_id=self.judge_id,
                raw_score=None,
                rationale="[MOCK ERROR] Simulated API error",
                abstained=True
            )
        
        # Otherwise return normal score
        return await super().score_dimension(dialogue, dimension, rubric, few_shot_examples)

