"""Base dataset adapter interface."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, Any, Optional
import json

from llm_eval.schema import Dialogue, Turn


class BaseDatasetAdapter(ABC):
    """Base class for dataset adapters."""
    
    def __init__(self, path: str | Path, **params: Any):
        """Initialize adapter with dataset path and optional parameters.
        
        Args:
            path: Path to dataset file(s) (can include wildcards)
            **params: Additional dataset-specific parameters
        """
        self.path = Path(path) if isinstance(path, str) else path
        self.params = params
    
    @abstractmethod
    def load(self) -> Iterator[Dialogue]:
        """Load and yield dialogues from the dataset.
        
        Yields:
            Dialogue objects conforming to the unified schema
        """
        pass
    
    def _load_jsonl(self, file_path: Path) -> Iterator[dict[str, Any]]:
        """Helper to load JSONL files line by line.
        
        Args:
            file_path: Path to JSONL file
            
        Yields:
            Parsed JSON objects
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    
    def _create_turn(self, conv_id: str, turn_index: int, speaker: str, text: str, 
                     meta: Optional[dict[str, Any]] = None) -> Turn:
        """Helper to create a Turn object.
        
        Args:
            conv_id: Conversation ID
            turn_index: Turn index
            speaker: Speaker role ("user" or "model")
            text: Turn text
            meta: Optional metadata
            
        Returns:
            Turn object
        """
        return Turn(
            conv_id=conv_id,
            turn_index=turn_index,
            speaker=speaker,  # type: ignore
            text=text,
            meta=meta or {}
        )
    
    def _create_dialogue(self, conv_id: str, turns: list[Turn], 
                        category: Optional[str] = None,
                        references: Optional[dict[str, Any]] = None) -> Dialogue:
        """Helper to create a Dialogue object.
        
        Args:
            conv_id: Conversation ID
            turns: List of turns
            category: Optional category label
            references: Optional reference data
            
        Returns:
            Dialogue object
        """
        return Dialogue(
            conv_id=conv_id,
            turns=turns,
            category=category,
            references=references
        )

