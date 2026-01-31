"""Base judge interface."""

from abc import ABC, abstractmethod
from typing import Any, Optional

from llm_eval.schema import Dialogue, DimensionScore


class BaseJudge(ABC):
    """Abstract base class for LLM judges."""
    
    def __init__(self, judge_id: str, **kwargs: Any):
        """Initialize judge.
        
        Args:
            judge_id: Unique identifier for this judge
            **kwargs: Additional configuration
        """
        self.judge_id = judge_id
        self.config = kwargs
    
    @abstractmethod
    async def score_dimension(
        self,
        dialogue: Dialogue,
        dimension: str,
        rubric: str,
        few_shot_examples: Optional[list[dict[str, Any]]] = None
    ) -> DimensionScore:
        """Score a dialogue on a specific dimension.
        
        Args:
            dialogue: Dialogue to score
            dimension: Dimension to evaluate
            rubric: Scoring rubric with criteria
            few_shot_examples: Optional few-shot examples
            
        Returns:
            DimensionScore with score and rationale
        """
        pass
    
    @abstractmethod
    async def pairwise_compare(
        self,
        dialogue_a: Dialogue,
        dialogue_b: Dialogue,
        dimension: Optional[str] = None
    ) -> dict[str, Any]:
        """Compare two dialogues pairwise.
        
        Args:
            dialogue_a: First dialogue
            dialogue_b: Second dialogue
            dimension: Optional dimension to focus comparison
            
        Returns:
            Comparison result with winner and rationale
        """
        pass
    
    def format_dialogue_for_prompt(self, dialogue: Dialogue) -> str:
        """Format dialogue for inclusion in a prompt.
        
        Args:
            dialogue: Dialogue to format
            
        Returns:
            Formatted dialogue string
        """
        lines = []
        for turn in dialogue.turns:
            role = "User" if turn.speaker == "user" else "Assistant"
            lines.append(f"{role}: {turn.text}")
        return "\n".join(lines)
    
    async def close(self) -> None:
        """Close any resources (HTTP clients, connections, etc.).
        
        This method should be overridden by judges that use resources requiring cleanup.
        """
        pass

