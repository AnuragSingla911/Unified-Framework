"""Google Gemini-based judge implementation."""

import json
import os
from typing import Any, Optional, Union
import asyncio

try:
    from google import genai
except ImportError:
    genai = None

from llm_eval.judges.base import BaseJudge
from llm_eval.judges.prompt_builder import PromptBuilder, DimensionRubric
from llm_eval.schema import Dialogue, DimensionScore


class GeminiJudge(BaseJudge):
    """Judge using Google Gemini models (gemini-2.5-flash, etc.)."""
    
    def __init__(
        self,
        judge_id: str,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        max_retries: int = 3,
        **kwargs: Any
    ):
        """Initialize Gemini judge.
        
        Args:
            judge_id: Unique judge identifier
            model: Gemini model name
            temperature: Sampling temperature
            max_retries: Number of retries on failure
            **kwargs: Additional config
        """
        super().__init__(judge_id, **kwargs)
        
        if genai is None:
            raise ImportError("google-genai package required for GeminiJudge")
        
        self.model_name = model
        self.temperature = temperature
        self.max_retries = max_retries
        
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY environment variable required")
        
        # Initialize client with API key
        self.client = genai.Client(api_key=api_key)
    
    async def score_dimension(
        self,
        dialogue: Dialogue,
        dimension: str,
        rubric: Union[str, DimensionRubric],
        few_shot_examples: Optional[list[dict[str, Any]]] = None
    ) -> DimensionScore:
        """Score a dialogue on a specific dimension using Gemini."""
        # Build rubric if string provided
        if isinstance(rubric, str):
            rubric_obj = DimensionRubric(
                dimension=dimension,
                description=rubric,
                criteria=rubric,
                scale={1: "Poor", 3: "Adequate", 5: "Excellent"},
                few_shot_examples=few_shot_examples or []
            )
        else:
            rubric_obj = rubric
        
        # Build prompt
        prompt = PromptBuilder.build_dimension_prompt(dialogue, rubric_obj)
        
        # Call Gemini with retries
        for attempt in range(self.max_retries):
            try:
                # Use new Gemini API client
                response = await asyncio.to_thread(
                    lambda: self.client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config={
                            "temperature": self.temperature,
                            "response_mime_type": "application/json"
                        }
                    )
                )
                print(f"Response: {response}")
                content = response.text
                if not content:
                    raise ValueError("Empty response from Gemini")
                
                result = json.loads(content)
                
                # Handle abstention
                if result.get("abstained"):
                    return DimensionScore(
                        conv_id=dialogue.conv_id,
                        unit="conversation",
                        dimension=dimension,  # type: ignore
                        judge_id=self.judge_id,
                        raw_score=None,
                        rationale=result.get("rationale"),
                        abstained=True
                    )
                
                # Normal score
                return DimensionScore(
                    conv_id=dialogue.conv_id,
                    unit="conversation",
                    dimension=dimension,  # type: ignore
                    judge_id=self.judge_id,
                    raw_score=float(result["score"]),
                    rationale=result.get("rationale"),
                    abstained=False
                )
            
            except Exception as e:
                print("error: ", e)
                if attempt == self.max_retries - 1:
                    # Final attempt failed, return abstention
                    return DimensionScore(
                        conv_id=dialogue.conv_id,
                        unit="conversation",
                        dimension=dimension,  # type: ignore
                        judge_id=self.judge_id,
                        raw_score=None,
                        rationale=f"Error: {str(e)}",
                        abstained=True
                    )
                # Wait before retry
                await asyncio.sleep(2 ** attempt)
    
    async def pairwise_compare(
        self,
        dialogue_a: Dialogue,
        dialogue_b: Dialogue,
        dimension: Optional[str] = None
    ) -> dict[str, Any]:
        """Compare two dialogues pairwise using Gemini."""
        prompt, order_mapping = PromptBuilder.build_pairwise_prompt(
            dialogue_a, dialogue_b, dimension
        )
        
        for attempt in range(self.max_retries):
            try:
                response = await asyncio.to_thread(
                    lambda: self.client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config={
                            "temperature": self.temperature,
                            "response_mime_type": "application/json"
                        }
                    )
                )
                
                content = response.text
                if not content:
                    raise ValueError("Empty response from Gemini")
                
                result = json.loads(content)
                
                return {
                    "winner": result["winner"],
                    "rationale": result.get("rationale"),
                    "order_mapping": order_mapping
                }
            
            except Exception as e:
                if attempt == self.max_retries - 1:
                    return {
                        "winner": "tie",
                        "rationale": f"Error: {str(e)}",
                        "order_mapping": order_mapping
                    }
                await asyncio.sleep(2 ** attempt)
        
        # Fallback
        return {"winner": "tie", "rationale": "Max retries exceeded", "order_mapping": order_mapping}
