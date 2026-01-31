"""OpenAI-based judge implementation."""

from itertools import count
import json
import os
from typing import Any, Optional, Union
import asyncio

try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None

from llm_eval.judges.base import BaseJudge
from llm_eval.judges.prompt_builder import PromptBuilder, DimensionRubric
from llm_eval.schema import Dialogue, DimensionScore


class OpenAIJudge(BaseJudge):
    """Judge using OpenAI models (GPT-4, GPT-3.5, etc.)."""
    
    def __init__(
        self,
        judge_id: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_retries: int = 3,
        **kwargs: Any
    ):
        """Initialize OpenAI judge.
        
        Args:
            judge_id: Unique judge identifier
            model: OpenAI model name
            temperature: Sampling temperature
            max_retries: Number of retries on failure
            **kwargs: Additional config
        """
        super().__init__(judge_id, **kwargs)
        
        if AsyncOpenAI is None:
            raise ImportError("openai package required for OpenAIJudge")
        
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable required")
        
        self.client = AsyncOpenAI(api_key=api_key)
    
    async def score_dimension(
        self,
        dialogue: Dialogue,
        dimension: str,
        rubric: Union[str, DimensionRubric],
        few_shot_examples: Optional[list[dict[str, Any]]] = None
    ) -> DimensionScore:
        """Score a dialogue on a specific dimension using OpenAI."""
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
        
        # Call OpenAI with retries
        for attempt in range(self.max_retries):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    response_format={"type": "json_object"}
                )
                print(f"Response: {response}")
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("Empty response from OpenAI")
                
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
                print(f"Error: {e}")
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
        """Compare two dialogues pairwise using OpenAI."""
        prompt, order_mapping = PromptBuilder.build_pairwise_prompt(
            dialogue_a, dialogue_b, dimension
        )
        
        for attempt in range(self.max_retries):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    response_format={"type": "json_object"}
                )
                print(f"Response: {response}")
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("Empty response from OpenAI")
                
                result = json.loads(content)
                
                return {
                    "winner": result["winner"],
                    "rationale": result.get("rationale"),
                    "order_mapping": order_mapping
                }
            
            except Exception as e:
                print(f"Error: {e}")
                if attempt == self.max_retries - 1:
                    return {
                        "winner": "tie",
                        "rationale": f"Error: {str(e)}",
                        "order_mapping": order_mapping
                    }
                await asyncio.sleep(2 ** attempt)
        
        # Fallback
        return {"winner": "tie", "rationale": "Max retries exceeded", "order_mapping": order_mapping}
    
    async def close(self) -> None:
        """Close HTTP client connections."""
        if not hasattr(self, 'client'):
            return
        
        try:
            # Try to close the client directly if it has aclose
            if hasattr(self.client, 'aclose'):
                await self.client.aclose()
            # Try to access and close underlying httpx client
            elif hasattr(self.client, '_client'):
                http_client = self.client._client
                if hasattr(http_client, 'aclose'):
                    await http_client.aclose()
        except Exception:
            pass  # Ignore errors during cleanup

