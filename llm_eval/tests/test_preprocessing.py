"""Tests for preprocessing utilities."""

import pytest
from llm_eval.schema import Turn, Dialogue
from llm_eval.preprocessing import DialogueFilter, DatasetBalancer, DialogueWindower


class TestDialogueFilter:
    """Tests for DialogueFilter."""
    
    @pytest.fixture
    def sample_dialogues(self):
        """Sample dialogues for testing."""
        return [
            Dialogue(
                conv_id="short",
                turns=[
                    Turn(conv_id="short", turn_index=0, speaker="user", text="Hi"),
                    Turn(conv_id="short", turn_index=1, speaker="model", text="Hello")
                ]
            ),
            Dialogue(
                conv_id="long",
                turns=[
                    Turn(conv_id="long", turn_index=i, speaker="user" if i % 2 == 0 else "model", text=f"Turn {i}")
                    for i in range(10)
                ]
            ),
            Dialogue(
                conv_id="empty_response",
                turns=[
                    Turn(conv_id="empty_response", turn_index=0, speaker="user", text="Hi"),
                    Turn(conv_id="empty_response", turn_index=1, speaker="model", text="   ")
                ]
            )
        ]
    
    def test_by_min_turns(self, sample_dialogues):
        """Test minimum turns filter."""
        filter_fn = DialogueFilter.by_min_turns(5)
        filtered = [d for d in sample_dialogues if filter_fn(d)]
        assert len(filtered) == 1
        assert filtered[0].conv_id == "long"
    
    def test_by_max_turns(self, sample_dialogues):
        """Test maximum turns filter."""
        filter_fn = DialogueFilter.by_max_turns(3)
        filtered = [d for d in sample_dialogues if filter_fn(d)]
        assert len(filtered) == 2
    
    def test_exclude_empty_responses(self, sample_dialogues):
        """Test empty response filter."""
        filtered = [d for d in sample_dialogues if DialogueFilter.exclude_empty_responses(d)]
        assert len(filtered) == 2
        assert all(d.conv_id != "empty_response" for d in filtered)


class TestDatasetBalancer:
    """Tests for DatasetBalancer."""
    
    @pytest.fixture
    def imbalanced_dialogues(self):
        """Imbalanced dataset for testing."""
        dialogues = []
        # Category A: 10 dialogues
        for i in range(10):
            dialogues.append(Dialogue(
                conv_id=f"cat_a_{i}",
                turns=[Turn(conv_id=f"cat_a_{i}", turn_index=0, speaker="user", text="Hi")],
                category="A"
            ))
        # Category B: 3 dialogues
        for i in range(3):
            dialogues.append(Dialogue(
                conv_id=f"cat_b_{i}",
                turns=[Turn(conv_id=f"cat_b_{i}", turn_index=0, speaker="user", text="Hi")],
                category="B"
            ))
        return dialogues
    
    def test_undersample_balancing(self, imbalanced_dialogues):
        """Test undersample balancing."""
        balancer = DatasetBalancer(seed=42)
        balanced = balancer.balance_by_category(imbalanced_dialogues, strategy="undersample")
        # Should have 3 from each category (min count)
        assert len(balanced) == 6
    
    def test_fixed_balancing(self, imbalanced_dialogues):
        """Test fixed count balancing."""
        balancer = DatasetBalancer(seed=42)
        balanced = balancer.balance_by_category(
            imbalanced_dialogues, 
            strategy="fixed",
            target_count=5
        )
        # Should have 5 from each category
        assert len(balanced) == 10


class TestDialogueWindower:
    """Tests for DialogueWindower."""
    
    @pytest.fixture
    def long_dialogue(self):
        """Long dialogue for windowing."""
        return Dialogue(
            conv_id="long",
            turns=[
                Turn(conv_id="long", turn_index=i, speaker="user" if i % 2 == 0 else "model", text=f"Turn {i}")
                for i in range(20)
            ]
        )
    
    def test_sliding_window(self, long_dialogue):
        """Test sliding window."""
        windows = DialogueWindower.sliding_window(
            long_dialogue,
            window_size=6,
            stride=3
        )
        assert len(windows) > 1
        # Each window should have at most 6 turns
        assert all(len(w.turns) <= 6 for w in windows)
    
    def test_exchange_windows(self, long_dialogue):
        """Test exchange-based windowing."""
        windows = DialogueWindower.exchange_windows(
            long_dialogue,
            exchanges_per_window=3,
            overlap=1
        )
        assert len(windows) > 1

