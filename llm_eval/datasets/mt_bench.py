"""MT-Bench and MT-Bench-101 dataset adapters."""

from pathlib import Path
from typing import Iterator, Any
import glob

from llm_eval.datasets.base import BaseDatasetAdapter
from llm_eval.schema import Dialogue


class MTBenchAdapter(BaseDatasetAdapter):
    """Adapter for MT-Bench multi-turn benchmark.
    
    MT-Bench contains expert-curated multi-turn conversations across
    various categories for controlled evaluation.
    
    Expected format:
    {
        "question_id": "mt_001",
        "category": "reasoning",
        "turns": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
        ],
        "reference": "...",
        "model": "model_name"
    }
    """
    
    def load(self) -> Iterator[Dialogue]:
        """Load MT-Bench dialogues."""
        if '*' in str(self.path):
            files = glob.glob(str(self.path))
        else:
            files = [str(self.path)]
        
        for file_path in files:
            for item in self._load_jsonl(Path(file_path)):
                yield self._parse_item(item)
    
    def _parse_item(self, item: dict[str, Any]) -> Dialogue:
        """Parse an MT-Bench item into a Dialogue."""
        conv_id = str(item["question_id"])  # Convert to string for Pydantic validation
        turns = []
        
        # Handle both formats:
        # 1. Simple strings (question.jsonl): ["prompt1", "prompt2"]
        # 2. Full conversations: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        for idx, msg in enumerate(item["turns"]):
            if isinstance(msg, str):
                # Simple format - just user prompts
                turns.append(self._create_turn(
                    conv_id=conv_id,
                    turn_index=idx,
                    speaker="user",
                    text=msg,
                    meta={"model": item.get("model")}
                ))
            elif isinstance(msg, dict):
                # Full conversation format
                speaker = "user" if msg["role"] == "user" else "model"
                turns.append(self._create_turn(
                    conv_id=conv_id,
                    turn_index=idx,
                    speaker=speaker,
                    text=msg["content"],
                    meta={"model": item.get("model")}
                ))
        
        references = {}
        if "reference" in item:
            references["reference_answer"] = item["reference"]
        if "model" in item:
            references["model"] = item["model"]
        
        return self._create_dialogue(
            conv_id=conv_id,
            turns=turns,
            category=item.get("category"),
            references=references if references else None
        )


class MTBench101Adapter(BaseDatasetAdapter):
    """Adapter for MT-Bench-101 extended benchmark.
    
    MT-Bench-101 is an extended version of MT-Bench with additional
    categories and more challenging multi-turn scenarios.
    
    Expected format: Same as MT-Bench
    """
    
    def load(self) -> Iterator[Dialogue]:
        """Load MT-Bench-101 dialogues."""
        if '*' in str(self.path):
            files = glob.glob(str(self.path))
        else:
            files = [str(self.path)]
        
        for file_path in files:
            for item in self._load_jsonl(Path(file_path)):
                yield self._parse_item(item)
    
    def _parse_item(self, item: dict[str, Any]) -> Dialogue:
        """Parse an MT-Bench-101 item into a Dialogue."""
        conv_id = str(item["question_id"])  # Convert to string for Pydantic validation
        turns = []
        
        # Handle both formats (same as MT-Bench)
        for idx, msg in enumerate(item["turns"]):
            if isinstance(msg, str):
                # Simple format - just user prompts
                turns.append(self._create_turn(
                    conv_id=conv_id,
                    turn_index=idx,
                    speaker="user",
                    text=msg,
                    meta={
                        "model": item.get("model"),
                        "difficulty": item.get("difficulty", "medium")
                    }
                ))
            elif isinstance(msg, dict):
                # Full conversation format
                speaker = "user" if msg["role"] == "user" else "model"
                turns.append(self._create_turn(
                    conv_id=conv_id,
                    turn_index=idx,
                    speaker=speaker,
                    text=msg["content"],
                    meta={
                        "model": item.get("model"),
                        "difficulty": item.get("difficulty", "medium")
                    }
                ))
        
        references = {}
        if "reference" in item:
            references["reference_answer"] = item["reference"]
        if "model" in item:
            references["model"] = item["model"]
        if "difficulty" in item:
            references["difficulty"] = item["difficulty"]
        
        return self._create_dialogue(
            conv_id=conv_id,
            turns=turns,
            category=item.get("category"),
            references=references if references else None
        )

