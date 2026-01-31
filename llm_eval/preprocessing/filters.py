"""Filtering utilities for dialogue data."""

from typing import Callable
from llm_eval.schema import Dialogue


class DialogueFilter:
    """Apply various filters to dialogue data."""
    
    @staticmethod
    def by_min_turns(min_turns: int) -> Callable[[Dialogue], bool]:
        """Filter dialogues with minimum number of turns.
        
        Args:
            min_turns: Minimum number of turns required
            
        Returns:
            Filter function
        """
        def filter_fn(dialogue: Dialogue) -> bool:
            return len(dialogue.turns) >= min_turns
        return filter_fn
    
    @staticmethod
    def by_max_turns(max_turns: int) -> Callable[[Dialogue], bool]:
        """Filter dialogues with maximum number of turns.
        
        Args:
            max_turns: Maximum number of turns allowed
            
        Returns:
            Filter function
        """
        def filter_fn(dialogue: Dialogue) -> bool:
            return len(dialogue.turns) <= max_turns
        return filter_fn
    
    @staticmethod
    def by_category(categories: list[str]) -> Callable[[Dialogue], bool]:
        """Filter dialogues by category.
        
        Args:
            categories: List of allowed categories
            
        Returns:
            Filter function
        """
        def filter_fn(dialogue: Dialogue) -> bool:
            return dialogue.category in categories if dialogue.category else False
        return filter_fn
    
    @staticmethod
    def by_min_text_length(min_length: int) -> Callable[[Dialogue], bool]:
        """Filter dialogues where model turns meet minimum text length.
        
        Args:
            min_length: Minimum character length for model responses
            
        Returns:
            Filter function
        """
        def filter_fn(dialogue: Dialogue) -> bool:
            model_turns = dialogue.get_model_turns()
            if not model_turns:
                return False
            return all(len(turn.text) >= min_length for turn in model_turns)
        return filter_fn
    
    @staticmethod
    def by_complete_exchanges(dialogue: Dialogue) -> bool:
        """Filter dialogues with complete user-model exchanges.
        
        A complete exchange requires alternating user and model turns,
        starting with user and ending with model.
        
        Args:
            dialogue: Dialogue to check
            
        Returns:
            True if dialogue has complete exchanges
        """
        if len(dialogue.turns) < 2 or len(dialogue.turns) % 2 != 0:
            return False
        
        # Check alternating pattern
        for i, turn in enumerate(dialogue.turns):
            expected_speaker = "user" if i % 2 == 0 else "model"
            if turn.speaker != expected_speaker:
                return False
        
        return True
    
    @staticmethod
    def exclude_empty_responses(dialogue: Dialogue) -> bool:
        """Filter out dialogues with empty model responses.
        
        Args:
            dialogue: Dialogue to check
            
        Returns:
            True if all model responses are non-empty
        """
        model_turns = dialogue.get_model_turns()
        return all(turn.text.strip() for turn in model_turns)
    
    @staticmethod
    def apply_filters(
        dialogues: list[Dialogue],
        filters: list[Callable[[Dialogue], bool]]
    ) -> list[Dialogue]:
        """Apply multiple filters to a list of dialogues.
        
        Args:
            dialogues: List of dialogues to filter
            filters: List of filter functions
            
        Returns:
            Filtered list of dialogues
        """
        result = dialogues
        for filter_fn in filters:
            result = [d for d in result if filter_fn(d)]
        return result

