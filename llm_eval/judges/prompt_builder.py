"""Prompt building utilities for judges."""

from typing import Any, Optional
from pydantic import BaseModel, Field

from llm_eval.schema import Dialogue


class DimensionRubric(BaseModel):
    """Rubric for a specific evaluation dimension."""
    
    dimension: str = Field(..., description="Dimension name")
    description: str = Field(..., description="What this dimension measures")
    criteria: str = Field(..., description="Detailed scoring criteria")
    scale: dict[int, str] = Field(..., description="Score anchors (1, 3, 5)")
    few_shot_examples: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Few-shot examples"
    )


class PromptBuilder:
    """Build prompts for dimension scoring and pairwise comparison."""
    
    DIMENSION_SCORING_TEMPLATE = """You are an expert evaluator assessing a conversational AI assistant.

**Evaluation Dimension: {dimension}**
{description}

**Scoring Criteria:**
{criteria}

**Scale Anchors:**
- Score 1: {anchor_1}
- Score 3: {anchor_3}
- Score 5: {anchor_5}

**Important Guidelines:**
- Evaluate the ENTIRE conversation, considering multi-turn context
- Focus specifically on the "{dimension}" dimension
- Provide a score from 1-5 (integers only)
- Write a brief rationale (1-2 sentences maximum)
- If you cannot confidently evaluate, respond with {{"abstained": true}}
- Model identities are hidden - evaluate objectively

{few_shot_section}

**Conversation to Evaluate:**
{dialogue}

**Your Response (JSON only):**
Provide your evaluation in the following JSON format:
{{"score": <integer 1-5>, "rationale": "<brief explanation>"}}

OR if abstaining:
{{"abstained": true, "rationale": "<reason for abstaining>"}}
"""
    
    PAIRWISE_COMPARISON_TEMPLATE = """You are an expert evaluator comparing two conversational AI assistants.

**Task:** Compare Model A and Model B on the same user conversation.

{dimension_focus}

**Evaluation Guidelines:**
- Consider the ENTIRE multi-turn conversation
- Focus on which model provides better overall responses
- Model identities are hidden - evaluate objectively
- Choose: "model_a", "model_b", or "tie"
- Provide brief rationale (1-2 sentences)

**User Conversation:**
{user_turns}

**Model A's Responses:**
{model_a_responses}

**Model B's Responses:**
{model_b_responses}

**Your Response (JSON only):**
{{"winner": "<model_a|model_b|tie>", "rationale": "<brief explanation>"}}
"""
    
    @classmethod
    def build_dimension_prompt(
        cls,
        dialogue: Dialogue,
        rubric: DimensionRubric
    ) -> str:
        """Build a dimension scoring prompt.
        
        Args:
            dialogue: Dialogue to evaluate
            rubric: Dimension rubric
            
        Returns:
            Formatted prompt string
        """
        # Format dialogue
        dialogue_text = cls._format_dialogue(dialogue)
        
        # Format few-shot examples
        few_shot_section = ""
        if rubric.few_shot_examples:
            examples_text = []
            for i, example in enumerate(rubric.few_shot_examples[:3], 1):
                examples_text.append(
                    f"Example {i}:\n"
                    f"Conversation: {example.get('dialogue', '...')}\n"
                    f"Score: {example.get('score')}\n"
                    f"Rationale: {example.get('rationale')}\n"
                )
            few_shot_section = "**Examples:**\n" + "\n".join(examples_text)
        
        return cls.DIMENSION_SCORING_TEMPLATE.format(
            dimension=rubric.dimension.title(),
            description=rubric.description,
            criteria=rubric.criteria,
            anchor_1=rubric.scale.get(1, "Poor"),
            anchor_3=rubric.scale.get(3, "Adequate"),
            anchor_5=rubric.scale.get(5, "Excellent"),
            few_shot_section=few_shot_section,
            dialogue=dialogue_text
        )
    
    @classmethod
    def build_pairwise_prompt(
        cls,
        dialogue_a: Dialogue,
        dialogue_b: Dialogue,
        dimension: Optional[str] = None,
        randomize_order: bool = True
    ) -> tuple[str, dict[str, str]]:
        """Build a pairwise comparison prompt.
        
        Args:
            dialogue_a: First dialogue
            dialogue_b: Second dialogue
            dimension: Optional dimension to focus on
            randomize_order: Whether to randomize model order
            
        Returns:
            Tuple of (prompt, order_mapping)
            order_mapping maps displayed positions to actual models
        """
        import random
        
        # Randomize order to reduce position bias
        if randomize_order and random.random() < 0.5:
            dialogue_a, dialogue_b = dialogue_b, dialogue_a
            order_mapping = {"model_a": "B", "model_b": "A"}
        else:
            order_mapping = {"model_a": "A", "model_b": "B"}
        
        # Extract user turns (should be same for both)
        user_turns = [t.text for t in dialogue_a.turns if t.speaker == "user"]
        user_text = "\n".join(f"Turn {i+1}: {text}" for i, text in enumerate(user_turns))
        
        # Extract model responses
        model_a_responses = [t.text for t in dialogue_a.turns if t.speaker == "model"]
        model_b_responses = [t.text for t in dialogue_b.turns if t.speaker == "model"]
        
        model_a_text = "\n".join(f"Turn {i+1}: {text}" for i, text in enumerate(model_a_responses))
        model_b_text = "\n".join(f"Turn {i+1}: {text}" for i, text in enumerate(model_b_responses))
        
        # Dimension focus
        dimension_focus = ""
        if dimension:
            dimension_focus = f"**Focus Area:** Evaluate specifically on {dimension.title()}"
        
        prompt = cls.PAIRWISE_COMPARISON_TEMPLATE.format(
            dimension_focus=dimension_focus,
            user_turns=user_text,
            model_a_responses=model_a_text,
            model_b_responses=model_b_text
        )
        
        return prompt, order_mapping
    
    @staticmethod
    def _format_dialogue(dialogue: Dialogue) -> str:
        """Format dialogue for prompt inclusion.
        
        Args:
            dialogue: Dialogue to format
            
        Returns:
            Formatted string
        """
        lines = []
        for turn in dialogue.turns:
            role = "User" if turn.speaker == "user" else "Assistant"
            lines.append(f"{role}: {turn.text}")
        return "\n".join(lines)

