"""Chatbot Arena dataset adapter."""

from pathlib import Path
from typing import Iterator, Any
import glob

from llm_eval.datasets.base import BaseDatasetAdapter
from llm_eval.schema import Dialogue


class ChatbotArenaAdapter(BaseDatasetAdapter):
    """Adapter for Chatbot Arena human preference dataset.
    
    Chatbot Arena contains real-world conversations with human preference
    annotations for validating correlation with human judgments.
    
    Parameters:
        filter.drop_both_bad: Drop conversations where both responses rated bad
    
    Expected format:
    {
        "id": "arena_001",
        "conversation": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
        ],
        "model_a": "gpt-4",
        "model_b": "claude-3",
        "winner": "model_a",  # or "model_b" or "tie"
        "human_preference": {
            "model_a_rating": 4,
            "model_b_rating": 2
        },
        "category": "coding"
    }
    """
    
    def load(self) -> Iterator[Dialogue]:
        """Load Chatbot Arena dialogues with human preferences."""
        filter_params = self.params.get("filter", {})
        drop_both_bad = filter_params.get("drop_both_bad", True)
        
        if '*' in str(self.path):
            files = glob.glob(str(self.path))
        else:
            files = [str(self.path)]
        
        for file_path in files:
            for item in self._load_jsonl(Path(file_path)):
                # Apply filters
                if drop_both_bad and self._both_rated_bad(item):
                    continue
                
                # Yield dialogues for both models
                for model_key in ["model_a", "model_b"]:
                    if model_key in item:
                        dialogue = self._parse_item(item, model_key)
                        if dialogue is not None:  # Skip empty dialogues
                            yield dialogue
    
    def _both_rated_bad(self, item: dict[str, Any]) -> bool:
        """Check if both models were rated as bad."""
        prefs = item.get("human_preference", {})
        rating_a = prefs.get("model_a_rating", 3)
        rating_b = prefs.get("model_b_rating", 3)
        return rating_a <= 2 and rating_b <= 2
    
    def _parse_item(self, item: dict[str, Any], model_key: str) -> Dialogue | None:
        """Parse a Chatbot Arena item into a Dialogue for one model.
        
        Args:
            item: Raw arena item
            model_key: "model_a" or "model_b"
        """
        # Handle both 'id' and 'question_id' fields
        base_id = item.get("id") or item.get("question_id", "unknown")
        model_name = item.get(model_key, "unknown")
        conv_id = f"{base_id}_{model_key}"
        
        # Get the appropriate conversation for this model
        conversation_key = f"conversation_{model_key[-1]}"  # conversation_a or conversation_b
        conversation = item.get(conversation_key) or item.get("conversation", [])
        
        turns = []
        turn_idx = 0
        for msg in conversation:
            # Skip empty messages
            content = msg.get("content", "").strip()
            if not content:
                continue
                
            speaker = "user" if msg["role"] == "user" else "model"
            turns.append(self._create_turn(
                conv_id=conv_id,
                turn_index=turn_idx,
                speaker=speaker,
                text=content,
                meta={
                    "model": model_name,
                    "model_key": model_key
                }
            ))
            turn_idx += 1
        
        # Skip dialogues with no valid turns
        if not turns:
            return None
        
        # Include human preference data in references
        prefs = item.get("human_preference", {})
        winner = item.get("winner")
        
        # Determine if this model won
        is_winner = (
            (model_key == "model_a" and winner == "model_a") or
            (model_key == "model_b" and winner == "model_b")
        )
        is_tie = winner == "tie"
        
        references = {
            "model": model_name,
            "winner": winner,
            "is_winner": is_winner,
            "is_tie": is_tie,
            "human_rating": prefs.get(f"{model_key}_rating"),
            "opponent_model": item.get("model_b" if model_key == "model_a" else "model_a"),
            "opponent_rating": prefs.get(
                "model_b_rating" if model_key == "model_a" else "model_a_rating"
            )
        }
        
        return self._create_dialogue(
            conv_id=conv_id,
            turns=turns,
            category=item.get("category"),
            references=references
        )

