"""MultiChallenge dataset adapter for prompt enrichment."""

from pathlib import Path
from typing import Iterator, Any
import glob
import random

from llm_eval.datasets.base import BaseDatasetAdapter
from llm_eval.schema import Dialogue


class MultiChallengeAdapter(BaseDatasetAdapter):
    """Adapter for MultiChallenge long-context dataset.
    
    Used for extracting challenging examples to enrich rubrics and few-shot prompts.
    
    Parameters:
        window.unit: Windowing unit (sub_dialogue)
        window.max_turns: Maximum turns per window (default: 8)
        window.stride: Stride for sliding window (default: 4)
        sample.per_category: Number to sample per category (default: 50)
    
    Expected format:
    {
        "id": "mc_001",
        "dialogue": [
            {"speaker": "user", "text": "..."},
            {"speaker": "assistant", "text": "..."}
        ],
        "category": "multi_hop_reasoning",
        "difficulty": "hard",
        "context_length": 10
    }
    """
    
    def load(self) -> Iterator[Dialogue]:
        """Load and window MultiChallenge dialogues."""
        # Get parameters
        window_params = self.params.get("window", {})
        max_turns = window_params.get("max_turns", 8)
        stride = window_params.get("stride", 4)
        
        sample_params = self.params.get("sample", {})
        per_category = sample_params.get("per_category", 50)
        
        # Handle glob patterns
        if '*' in str(self.path):
            files = glob.glob(str(self.path), recursive=True)
        else:
            files = [str(self.path)]
        
        # Load all items and group by category
        category_items: dict[str, list[Dialogue]] = {}
        
        for file_path in files:
            for item in self._load_jsonl(Path(file_path)):
                dialogue = self._parse_item(item)
                category = dialogue.category or "default"
                
                if category not in category_items:
                    category_items[category] = []
                
                # Create windows from this dialogue
                windows = self._create_windows(dialogue, max_turns, stride)
                category_items[category].extend(windows)
        
        # Sample from each category
        for category, dialogues in category_items.items():
            if len(dialogues) > per_category:
                sampled = random.sample(dialogues, per_category)
            else:
                sampled = dialogues
            
            for dialogue in sampled:
                yield dialogue
    
    def _parse_item(self, item: dict[str, Any]) -> Dialogue:
        """Parse a MultiChallenge item into a Dialogue."""
        # Handle both field name formats
        conv_id = str(item.get("QUESTION_ID") or item.get("id", "unknown"))
        turns = []
        
        # Get conversation from either CONVERSATION or dialogue field
        conversation = item.get("CONVERSATION") or item.get("dialogue", [])
        
        for idx, msg in enumerate(conversation):
            # Handle both formats: {role, content} or {speaker, text}
            if "role" in msg:
                speaker = "user" if msg["role"] == "user" else "model"
                text = msg["content"]
            else:
                speaker = "user" if msg.get("speaker") == "user" else "model"
                text = msg.get("text", "")
            
            turns.append(self._create_turn(
                conv_id=conv_id,
                turn_index=idx,
                speaker=speaker,
                text=text,
                meta={
                    "axis": item.get("AXIS"),
                    "difficulty": item.get("difficulty"),
                    "context_length": item.get("context_length")
                }
            ))
        
        # Get category from AXIS or category field
        category = item.get("AXIS") or item.get("category", "general")
        
        return self._create_dialogue(
            conv_id=conv_id,
            turns=turns,
            category=category,
            references={
                "target_question": item.get("TARGET_QUESTION"),
                "pass_criteria": item.get("PASS_CRITERIA"),
                "difficulty": item.get("difficulty")
            }
        )
    
    def _create_windows(self, dialogue: Dialogue, max_turns: int, stride: int) -> list[Dialogue]:
        """Create sliding windows from a long dialogue.
        
        Args:
            dialogue: Original dialogue
            max_turns: Maximum turns per window
            stride: Window stride
            
        Returns:
            List of windowed dialogues
        """
        windows = []
        turns = dialogue.turns
        
        if len(turns) <= max_turns:
            return [dialogue]
        
        for start_idx in range(0, len(turns) - max_turns + 1, stride):
            end_idx = start_idx + max_turns
            window_turns = []
            
            # Re-index turns for the window
            for new_idx, turn in enumerate(turns[start_idx:end_idx]):
                window_turns.append(self._create_turn(
                    conv_id=f"{dialogue.conv_id}_w{start_idx}",
                    turn_index=new_idx,
                    speaker=turn.speaker,
                    text=turn.text,
                    meta={**turn.meta, "window_start": start_idx}
                ))
            
            windows.append(self._create_dialogue(
                conv_id=f"{dialogue.conv_id}_w{start_idx}",
                turns=window_turns,
                category=dialogue.category,
                references=dialogue.references
            ))
        
        return windows

