"""Core data models for the evaluation framework."""

from typing import Literal, Any, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class Turn(BaseModel):
    """A single turn in a conversation."""
    
    conv_id: str = Field(..., description="Unique conversation identifier")
    turn_index: int = Field(..., ge=0, description="Zero-indexed turn number")
    speaker: Literal["user", "model"] = Field(..., description="Who is speaking")
    text: str = Field(..., description="The content of the turn")
    meta: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    @field_validator("text")
    @classmethod
    def text_not_empty(cls, v: str) -> str:
        """Ensure text is not empty."""
        if not v or not v.strip():
            raise ValueError("Turn text cannot be empty")
        return v


class Dialogue(BaseModel):
    """A complete multi-turn conversation."""
    
    conv_id: str = Field(..., description="Unique conversation identifier")
    turns: list[Turn] = Field(..., min_length=1, description="List of conversation turns")
    category: Optional[str] = Field(None, description="Optional category/domain label")
    references: Optional[dict[str, Any]] = Field(None, description="Optional reference data")
    
    @field_validator("turns")
    @classmethod
    def validate_turn_sequence(cls, v: list[Turn]) -> list[Turn]:
        """Ensure turns are properly sequenced."""
        if not v:
            raise ValueError("Dialogue must have at least one turn")
        
        # Check turn indices are sequential
        for i, turn in enumerate(v):
            if turn.turn_index != i:
                raise ValueError(f"Turn indices must be sequential, expected {i} got {turn.turn_index}")
        
        return v
    
    def get_model_turns(self) -> list[Turn]:
        """Get only model turns."""
        return [t for t in self.turns if t.speaker == "model"]
    
    def get_user_turns(self) -> list[Turn]:
        """Get only user turns."""
        return [t for t in self.turns if t.speaker == "user"]
    
    def get_exchanges(self) -> list[tuple[Turn, Turn]]:
        """Get user-model exchange pairs."""
        exchanges = []
        for i in range(0, len(self.turns) - 1, 2):
            if (i + 1 < len(self.turns) and 
                self.turns[i].speaker == "user" and 
                self.turns[i + 1].speaker == "model"):
                exchanges.append((self.turns[i], self.turns[i + 1]))
        return exchanges


class DimensionScore(BaseModel):
    """A score for a specific evaluation dimension."""
    
    conv_id: str = Field(..., description="Conversation identifier")
    unit: Literal["exchange", "sub_dialogue", "conversation", "turn"] = Field(
        ..., description="Granularity of evaluation"
    )
    unit_index: Optional[int] = Field(None, description="Index if unit is exchange/turn/sub_dialogue")
    dimension: Literal[
        "relevance",
        "coherence", 
        "instruction",
        "factuality",
        "safety",
        "persona_tone",
        "helpfulness",
        "efficiency"
    ] = Field(..., description="The dimension being evaluated")
    judge_id: str = Field(..., description="Identifier of the judge")
    raw_score: Optional[float] = Field(None, ge=1.0, le=5.0, description="Raw score (1-5 scale)")
    rationale: Optional[str] = Field(None, description="Judge's reasoning (< 2 sentences)")
    abstained: bool = Field(False, description="Whether judge abstained from scoring")
    
    @model_validator(mode='after')
    def score_or_abstained(self) -> 'DimensionScore':
        """Ensure either score is provided or abstained is True."""
        if self.raw_score is None and not self.abstained:
            raise ValueError("Must provide score or set abstained=True")
        return self
    
    @field_validator("rationale")
    @classmethod
    def rationale_concise(cls, v: Optional[str]) -> Optional[str]:
        """Ensure rationale is concise."""
        if v and len(v) > 500:
            raise ValueError("Rationale should be < 2 sentences (~500 chars)")
        return v


class PairwiseComparison(BaseModel):
    """A pairwise comparison between two models."""
    
    conv_id: str = Field(..., description="Conversation identifier")
    model_a: str = Field(..., description="First model identifier")
    model_b: str = Field(..., description="Second model identifier")
    winner: Literal["model_a", "model_b", "tie"] = Field(..., description="Comparison winner")
    dimension: Optional[str] = Field(None, description="Optional dimension being compared")
    judge_id: str = Field(..., description="Judge making comparison")
    rationale: Optional[str] = Field(None, description="Reasoning for the choice")


class JudgeProfile(BaseModel):
    """Calibration profile for a judge."""
    
    judge_id: str = Field(..., description="Judge identifier")
    accuracy: float = Field(..., ge=0.0, le=1.0, description="Factual correctness accuracy on JudgeBench")
    position_bias: float = Field(..., description="Position bias coefficient")
    verbosity_bias: float = Field(..., description="Verbosity bias coefficient")
    self_preference: float = Field(..., description="Self-preference bias coefficient")
    mean_score: float = Field(..., description="Mean score across calibration set")
    std_score: float = Field(..., description="Score standard deviation")
    abstention_rate: float = Field(..., ge=0.0, le=1.0, description="Rate of abstention")
    passed_calibration: bool = Field(..., description="Whether judge passed calibration (>60% accuracy)")


class AggregatedScore(BaseModel):
    """Aggregated composite score for a model."""
    
    model_id: str = Field(..., description="Model identifier")
    composite_score: float = Field(..., description="Composite score across dimensions")
    dimension_scores: dict[str, float] = Field(..., description="Individual dimension scores")
    rank: int = Field(..., ge=1, description="Overall rank")
    confidence_interval: Optional[tuple[float, float]] = Field(None, description="95% CI from bootstrap")
    method: Literal["equal", "pca", "human_regression", "ahp"] = Field(
        ..., description="Aggregation method used"
    )


class BradleyTerryRanking(BaseModel):
    """Bradley-Terry model ranking results."""
    
    model_id: str = Field(..., description="Model identifier")
    skill_estimate: float = Field(..., description="Estimated skill parameter")
    rank: int = Field(..., ge=1, description="Rank based on skill")
    wins: int = Field(..., ge=0, description="Number of wins")
    losses: int = Field(..., ge=0, description="Number of losses")
    ties: int = Field(..., ge=0, description="Number of ties")
    ci_lower: Optional[float] = Field(None, description="Lower 95% CI from bootstrap")
    ci_upper: Optional[float] = Field(None, description="Upper 95% CI from bootstrap")

