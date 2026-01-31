"""Anthropic Claude-based judge implementation."""

import json
import os
import re
from typing import Any, Optional, Union
import asyncio

try:
    from anthropic import AsyncAnthropic
except ImportError:
    AsyncAnthropic = None

from llm_eval.judges.base import BaseJudge
from llm_eval.judges.prompt_builder import PromptBuilder, DimensionRubric
from llm_eval.schema import Dialogue, DimensionScore


class AnthropicJudge(BaseJudge):
    """Judge using Anthropic Claude models."""
    
    def __init__(
        self,
        judge_id: str,
        model: str = "claude-3-5-sonnet-20241022",
        temperature: float = 0.0,
        max_retries: int = 3,
        **kwargs: Any
    ):
        """Initialize Anthropic judge.
        
        Args:
            judge_id: Unique judge identifier
            model: Claude model name
            temperature: Sampling temperature
            max_retries: Number of retries on failure
            **kwargs: Additional config
        """
        super().__init__(judge_id, **kwargs)
        
        if AsyncAnthropic is None:
            raise ImportError("anthropic package required for AnthropicJudge")
        
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable required")
        
        self.client = AsyncAnthropic(api_key=api_key)

    @staticmethod
    def _response_to_text(response: Any) -> str:
        """Extract concatenated text from Anthropic response."""
        parts: list[str] = []
        for block in getattr(response, "content", []) or []:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        combined = "\n".join(parts).strip()
        if not combined:
            raise ValueError("Empty response from Claude")
        return combined

    @staticmethod
    def _parse_json_content(content: str) -> dict[str, Any]:
        """Parse JSON object from Claude text, tolerating extra commentary."""
        stripped = content.strip()
        if not stripped:
            raise ValueError("Empty response from Claude")

        # Remove Markdown code fences if present
        if stripped.startswith("```"):
            lines = [
                line for line in stripped.splitlines()
                if not line.startswith("```")
            ]
            stripped = "\n".join(lines).strip()

        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()
        for match in re.finditer(r"[{\[]", stripped):
            start = match.start()
            try:
                obj, _ = decoder.raw_decode(stripped[start:])
                return obj
            except json.JSONDecodeError:
                continue

        preview = stripped[:200]
        raise ValueError(f"Failed to parse JSON from Claude response: {preview}")
    
    @staticmethod
    def _build_dimension_tool() -> dict[str, Any]:
        """Tool schema for dimension scoring outputs."""
        return {
            "name": "record_dimension_score",
            "description": (
                "Return a JSON object with the dimension score evaluation."
                " Include the numerical score when provided."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "score": {
                        "type": "number",
                        "description": "Numeric score for the dimension (e.g. between 1 and 5)."
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Short explanation for the score."
                    },
                    "abstained": {
                        "type": "boolean",
                        "description": "Set true if unable to provide a score."
                    }
                },
                "required": ["rationale"],
                "additionalProperties": False
            }
        }

    @staticmethod
    def _build_pairwise_tool() -> dict[str, Any]:
        """Tool schema for pairwise comparison outputs."""
        return {
            "name": "record_pairwise_judgement",
            "description": "Return the winner between two answers in JSON format.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "winner": {
                        "type": "string",
                        "enum": ["a", "b", "tie"],
                        "description": "Winner identifier: 'a', 'b', or 'tie'."
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Explanation for the decision."
                    }
                },
                "required": ["winner"],
                "additionalProperties": False
            }
        }

    @staticmethod
    def _extract_tool_use(response: Any, tool_name: str) -> Optional[dict[str, Any]]:
        """Return input payload from specified tool call if present."""
        for block in getattr(response, "content", []) or []:
            block_type = getattr(block, "type", None)
            if block_type == "tool_use" and getattr(block, "name", None) == tool_name:
                tool_input = getattr(block, "input", None)
                if isinstance(tool_input, dict):
                    return tool_input
        return None
    
    async def score_dimension(
        self,
        dialogue: Dialogue,
        dimension: str,
        rubric: Union[str, DimensionRubric],
        few_shot_examples: Optional[list[dict[str, Any]]] = None
    ) -> DimensionScore:
        """Score a dialogue on a specific dimension using Claude."""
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
        
        # Call Claude with retries
        for attempt in range(self.max_retries):
            try:
                tool = self._build_dimension_tool()
                response = await self.client.messages.create(
                    model=self.model,
                    max_tokens=1024,
                    temperature=self.temperature,
                    tools=[tool],
                    tool_choice={"type": "tool", "name": tool["name"]},
                    messages=[{"role": "user", "content": prompt}]
                )
                print(f"Response: {response}")
                result = self._extract_tool_use(response, tool["name"])
                if result is None:
                    # Fallback to text parsing if tool output missing
                    content = self._response_to_text(response)
                    result = self._parse_json_content(content)
                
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
        """Compare two dialogues pairwise using Claude."""
        prompt, order_mapping = PromptBuilder.build_pairwise_prompt(
            dialogue_a, dialogue_b, dimension
        )
        
        for attempt in range(self.max_retries):
            try:
                tool = self._build_pairwise_tool()
                response = await self.client.messages.create(
                    model=self.model,
                    max_tokens=1024,
                    temperature=self.temperature,
                    tools=[tool],
                    tool_choice={"type": "tool", "name": tool["name"]},
                    messages=[{"role": "user", "content": prompt}]
                )
                
                result = self._extract_tool_use(response, tool["name"])
                if result is None:
                    content = self._response_to_text(response)
                    result = self._parse_json_content(content)
                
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

