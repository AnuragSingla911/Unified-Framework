"""Split Arena dataset into train/test sets."""

import random
from pathlib import Path
from typing import Any
import json

from llm_eval.schema import Dialogue


class ArenaSplitter:
    """Split Arena dataset into train/test by question_id to prevent leakage."""
    
    def __init__(self, train_ratio: float = 0.8, seed: int = 42):
        """Initialize splitter.
        
        Args:
            train_ratio: Fraction of data for training
            seed: Random seed for reproducibility
        """
        self.train_ratio = train_ratio
        self.seed = seed
        random.seed(seed)
    
    def split_pairwise_data(
        self,
        pairwise_data: list[dict[str, Any]],
        output_dir: Path | str
    ) -> dict[str, Any]:
        """Split pairwise comparison data into train/test.
        
        Args:
            pairwise_data: List of pairwise comparisons with structure:
                {
                    "question_id": str,
                    "model_a": str,
                    "model_b": str,
                    "winner": "model_a" | "model_b" | "tie",
                    "conversation_a": [...],
                    "conversation_b": [...]
                }
            output_dir: Directory to save train/test splits
        
        Returns:
            Dictionary with split statistics
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Group by question_id to prevent leakage
        question_groups: dict[str, list[dict[str, Any]]] = {}
        for item in pairwise_data:
            qid = item.get("question_id", "unknown")
            if qid not in question_groups:
                question_groups[qid] = []
            question_groups[qid].append(item)
        
        # Split question_ids
        question_ids = list(question_groups.keys())
        random.shuffle(question_ids)
        
        split_idx = int(len(question_ids) * self.train_ratio)
        train_qids = set(question_ids[:split_idx])
        test_qids = set(question_ids[split_idx:])
        
        # Assign items to train/test
        train_data = []
        test_data = []
        
        for qid, items in question_groups.items():
            if qid in train_qids:
                train_data.extend(items)
            else:
                test_data.extend(items)
        
        # Save splits
        train_file = output_dir / "arena_train.jsonl"
        test_file = output_dir / "arena_test.jsonl"
        
        with open(train_file, 'w') as f:
            for item in train_data:
                f.write(json.dumps(item) + '\n')
        
        with open(test_file, 'w') as f:
            for item in test_data:
                f.write(json.dumps(item) + '\n')
        
        # Calculate winner distribution for statistics
        train_winners = {"model_a": 0, "model_b": 0, "tie": 0}
        test_winners = {"model_a": 0, "model_b": 0, "tie": 0}
        
        for item in train_data:
            winner = item.get("winner", "").lower()
            if winner in train_winners:
                train_winners[winner] += 1
        
        for item in test_data:
            winner = item.get("winner", "").lower()
            if winner in test_winners:
                test_winners[winner] += 1
        
        stats = {
            "total_items": len(pairwise_data),
            "total_questions": len(question_ids),
            "train_questions": len(train_qids),
            "test_questions": len(test_qids),
            "train_items": len(train_data),
            "test_items": len(test_data),
            "train_ratio": len(train_data) / len(pairwise_data) if pairwise_data else 0,
            "seed": self.seed,
            "train_file": str(train_file),
            "test_file": str(test_file),
            "train_winners": train_winners,
            "test_winners": test_winners
        }
        
        # Save stats
        stats_file = output_dir / "split_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        return stats
    
    def load_and_split_from_file(
        self,
        input_file: Path | str,
        output_dir: Path | str,
        sample_size: int | None = None,
        balanced: bool = False
    ) -> dict[str, Any]:
        """Load pairwise data from file and split.
        
        Args:
            input_file: Path to input JSONL file
            output_dir: Directory to save splits
            sample_size: Optional sample size for testing
            balanced: If True, ensure equal number of model_a and model_b wins (balanced dataset)
        
        Returns:
            Dictionary with split statistics
        """
        # First pass: load and categorize by winner
        model_a_wins = []
        model_b_wins = []
        ties = []
        
        with open(input_file, 'r') as f:
            for line in f:
                item = json.loads(line)
                winner = item.get("winner", "").lower()
                
                if winner == "model_a":
                    model_a_wins.append(item)
                elif winner == "model_b":
                    model_b_wins.append(item)
                elif winner == "tie":
                    ties.append(item)
        
        console_print = lambda *args: None  # Will be overridden if needed
        
        if balanced:
            # Balance: take equal samples from model_a and model_b wins
            min_wins = min(len(model_a_wins), len(model_b_wins))
            
            if sample_size:
                # If sample_size specified, split it evenly between A and B wins
                per_class = sample_size // 2
                if per_class > min_wins:
                    per_class = min_wins
                sample_size = per_class * 2
            else:
                # Use all available balanced pairs
                per_class = min_wins
            
            # Sample equally from both classes
            random.shuffle(model_a_wins)
            random.shuffle(model_b_wins)
            
            balanced_data = model_a_wins[:per_class] + model_b_wins[:per_class]
            
            # Optionally add some ties if desired (for now, skip ties for balance)
            # You can add: balanced_data.extend(ties[:some_number])
            
            pairwise_data = balanced_data
            
            # Re-shuffle to mix A and B wins
            random.shuffle(pairwise_data)
            
        else:
            # No balancing: use all data
            pairwise_data = model_a_wins + model_b_wins + ties
            
            if sample_size:
                random.shuffle(pairwise_data)
                pairwise_data = pairwise_data[:sample_size]
        
        return self.split_pairwise_data(pairwise_data, output_dir)

