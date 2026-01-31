"""Tests for core schema models."""

import pytest
from llm_eval.schema import Turn, Dialogue, DimensionScore


class TestTurn:
    """Tests for Turn model."""
    
    def test_turn_creation(self):
        """Test basic turn creation."""
        turn = Turn(
            conv_id="test_001",
            turn_index=0,
            speaker="user",
            text="Hello, how are you?"
        )
        assert turn.conv_id == "test_001"
        assert turn.turn_index == 0
        assert turn.speaker == "user"
        assert turn.text == "Hello, how are you?"
    
    def test_turn_validation_empty_text(self):
        """Test that empty text raises validation error."""
        with pytest.raises(ValueError):
            Turn(
                conv_id="test_001",
                turn_index=0,
                speaker="user",
                text=""
            )
    
    def test_turn_with_metadata(self):
        """Test turn with metadata."""
        turn = Turn(
            conv_id="test_001",
            turn_index=0,
            speaker="model",
            text="I'm doing well, thanks!",
            meta={"temperature": 0.7, "tokens": 10}
        )
        assert turn.meta["temperature"] == 0.7
        assert turn.meta["tokens"] == 10


class TestDialogue:
    """Tests for Dialogue model."""
    
    def test_dialogue_creation(self):
        """Test basic dialogue creation."""
        turns = [
            Turn(conv_id="test_001", turn_index=0, speaker="user", text="Hi"),
            Turn(conv_id="test_001", turn_index=1, speaker="model", text="Hello")
        ]
        dialogue = Dialogue(conv_id="test_001", turns=turns)
        assert len(dialogue.turns) == 2
    
    def test_dialogue_validation_sequence(self):
        """Test turn sequence validation."""
        turns = [
            Turn(conv_id="test_001", turn_index=0, speaker="user", text="Hi"),
            Turn(conv_id="test_001", turn_index=2, speaker="model", text="Hello")  # Wrong index
        ]
        with pytest.raises(ValueError):
            Dialogue(conv_id="test_001", turns=turns)
    
    def test_get_model_turns(self):
        """Test extracting model turns."""
        turns = [
            Turn(conv_id="test_001", turn_index=0, speaker="user", text="Hi"),
            Turn(conv_id="test_001", turn_index=1, speaker="model", text="Hello"),
            Turn(conv_id="test_001", turn_index=2, speaker="user", text="How are you?"),
            Turn(conv_id="test_001", turn_index=3, speaker="model", text="I'm good!")
        ]
        dialogue = Dialogue(conv_id="test_001", turns=turns)
        model_turns = dialogue.get_model_turns()
        assert len(model_turns) == 2
        assert all(t.speaker == "model" for t in model_turns)
    
    def test_get_exchanges(self):
        """Test extracting user-model exchanges."""
        turns = [
            Turn(conv_id="test_001", turn_index=0, speaker="user", text="Hi"),
            Turn(conv_id="test_001", turn_index=1, speaker="model", text="Hello"),
            Turn(conv_id="test_001", turn_index=2, speaker="user", text="How are you?"),
            Turn(conv_id="test_001", turn_index=3, speaker="model", text="I'm good!")
        ]
        dialogue = Dialogue(conv_id="test_001", turns=turns)
        exchanges = dialogue.get_exchanges()
        assert len(exchanges) == 2
        assert exchanges[0][0].speaker == "user"
        assert exchanges[0][1].speaker == "model"


class TestDimensionScore:
    """Tests for DimensionScore model."""
    
    def test_score_creation(self):
        """Test basic score creation."""
        score = DimensionScore(
            conv_id="test_001",
            unit="conversation",
            dimension="relevance",
            judge_id="gpt-4o-mini",
            raw_score=4.0,
            rationale="The response is highly relevant."
        )
        assert score.raw_score == 4.0
        assert score.dimension == "relevance"
    
    def test_score_validation_range(self):
        """Test score range validation."""
        with pytest.raises(ValueError):
            DimensionScore(
                conv_id="test_001",
                unit="conversation",
                dimension="relevance",
                judge_id="gpt-4o-mini",
                raw_score=6.0  # Out of range
            )
    
    def test_abstained_score(self):
        """Test abstained score."""
        score = DimensionScore(
            conv_id="test_001",
            unit="conversation",
            dimension="relevance",
            judge_id="gpt-4o-mini",
            raw_score=None,
            abstained=True,
            rationale="Insufficient information to judge."
        )
        assert score.abstained is True
        assert score.raw_score is None

