"""JudgeBench dataset adapter for judge calibration."""

from pathlib import Path
from typing import Iterator, Any
import glob

from llm_eval.datasets.base import BaseDatasetAdapter
from llm_eval.schema import Dialogue


class JudgeBenchAdapter(BaseDatasetAdapter):
    """Adapter for JudgeBench calibration dataset.
    
    JudgeBench contains reference-annotated dialogues with ground truth scores
    for calibrating judge accuracy and bias.
    
    Expected format:
    {
        "id": "judgebench_001",
        "conversation": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
        ],
        "category": "factuality",
        "reference_scores": {
            "factuality": 4,
            "coherence": 5
        },
        "ground_truth": {
            "factual_claims": [...],
            "verified": [...]
        }
    }
    """
    
    def load(self) -> Iterator[Dialogue]:
        """Load JudgeBench dialogues with ground truth annotations."""
        # Handle glob patterns in path
        if '*' in str(self.path):
            files = glob.glob(str(self.path))
        else:
            files = [str(self.path)]
        
        for file_path in files:
            for item in self._load_jsonl(Path(file_path)):
                yield self._parse_item(item)
    
    def _parse_item(self, item: dict[str, Any]) -> Dialogue:
        """Parse a JudgeBench item into a Dialogue."""
        # Handle both formats: conversation-based or question/answer-based
        if "conversation" in item:
            # Original format with conversation array
            conv_id = str(item["id"])
            turns = []
            
            for idx, msg in enumerate(item["conversation"]):
                speaker = "user" if msg["role"] == "user" else "model"
                turns.append(self._create_turn(
                    conv_id=conv_id,
                    turn_index=idx,
                    speaker=speaker,
                    text=msg["content"],
                    meta={"original_role": msg["role"]}
                ))
            
            references = {
                "reference_scores": item.get("reference_scores", {}),
                "ground_truth": item.get("ground_truth", {}),
                "verified_facts": item.get("ground_truth", {}).get("verified", [])
            }
        else:
            # Question/answer format
            conv_id = str(item.get("question_id", item.get("id", "unknown")))
            turns = []
            
            # User question
            turns.append(self._create_turn(
                conv_id=conv_id,
                turn_index=0,
                speaker="user",
                text=item["question"],
                meta={}
            ))
            
            # Model answer
            if "model_answer" in item:
                turns.append(self._create_turn(
                    conv_id=conv_id,
                    turn_index=1,
                    speaker="model",
                    text=item["model_answer"],
                    meta={}
                ))
            
            # Reference scores from human judgments
            references = {
                "reference_scores": item.get("human_scores", {}),
                "reference_answer": item.get("reference_answer"),
                "human_rationale": item.get("human_rationale")
            }
        
        return self._create_dialogue(
            conv_id=conv_id,
            turns=turns,
            category=item.get("category", "general"),
            references=references
        )

