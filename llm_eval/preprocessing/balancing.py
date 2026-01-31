"""Dataset balancing utilities."""

from collections import defaultdict
import random
from typing import Literal, Optional

from llm_eval.schema import Dialogue


class DatasetBalancer:
    """Balance datasets across categories and other dimensions."""
    
    def __init__(self, seed: int = 42):
        """Initialize balancer with random seed.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        random.seed(seed)
    
    def balance_by_category(
        self,
        dialogues: list[Dialogue],
        strategy: Literal["oversample", "undersample", "fixed"] = "undersample",
        target_count: Optional[int] = None
    ) -> list[Dialogue]:
        """Balance dialogues across categories.
        
        Args:
            dialogues: List of dialogues to balance
            strategy: Balancing strategy
                - "oversample": Duplicate from smaller categories
                - "undersample": Sample from larger categories
                - "fixed": Sample fixed count from each category
            target_count: Target count per category (for fixed strategy)
            
        Returns:
            Balanced list of dialogues
        """
        # Group by category
        by_category: dict[str, list[Dialogue]] = defaultdict(list)
        for dialogue in dialogues:
            category = dialogue.category or "default"
            by_category[category].append(dialogue)
        
        if not by_category:
            return dialogues
        
        # Apply strategy
        if strategy == "undersample":
            min_count = min(len(items) for items in by_category.values())
            balanced = []
            for items in by_category.values():
                balanced.extend(random.sample(items, min_count))
            return balanced
        
        elif strategy == "oversample":
            max_count = max(len(items) for items in by_category.values())
            balanced = []
            for items in by_category.values():
                if len(items) < max_count:
                    # Oversample with replacement
                    sampled = random.choices(items, k=max_count)
                    balanced.extend(sampled)
                else:
                    balanced.extend(items)
            return balanced
        
        elif strategy == "fixed":
            if target_count is None:
                raise ValueError("target_count required for fixed strategy")
            balanced = []
            for items in by_category.values():
                if len(items) >= target_count:
                    balanced.extend(random.sample(items, target_count))
                else:
                    # Oversample if needed
                    balanced.extend(random.choices(items, k=target_count))
            return balanced
        
        return dialogues
    
    def stratified_split(
        self,
        dialogues: list[Dialogue],
        train_ratio: float = 0.8,
        stratify_by: Literal["category", "length"] = "category"
    ) -> tuple[list[Dialogue], list[Dialogue]]:
        """Split dialogues into train/test with stratification.
        
        Args:
            dialogues: List of dialogues to split
            train_ratio: Ratio of data for training
            stratify_by: Stratification key
            
        Returns:
            Tuple of (train_dialogues, test_dialogues)
        """
        if stratify_by == "category":
            groups: dict[str, list[Dialogue]] = defaultdict(list)
            for dialogue in dialogues:
                category = dialogue.category or "default"
                groups[category].append(dialogue)
        
        elif stratify_by == "length":
            groups = defaultdict(list)
            for dialogue in dialogues:
                # Bin by turn count
                turn_count = len(dialogue.turns)
                length_bin = (turn_count // 2) * 2  # Round to even
                groups[f"len_{length_bin}"].append(dialogue)
        
        else:
            raise ValueError(f"Unknown stratify_by: {stratify_by}")
        
        # Split each group
        train = []
        test = []
        
        for items in groups.values():
            random.shuffle(items)
            split_idx = int(len(items) * train_ratio)
            train.extend(items[:split_idx])
            test.extend(items[split_idx:])
        
        return train, test
    
    def deduplicate(
        self,
        dialogues: list[Dialogue],
        by: Literal["conv_id", "text_hash"] = "conv_id"
    ) -> list[Dialogue]:
        """Remove duplicate dialogues.
        
        Args:
            dialogues: List of dialogues
            by: Deduplication key
                - "conv_id": By conversation ID
                - "text_hash": By hash of all turn texts
                
        Returns:
            Deduplicated list of dialogues
        """
        seen = set()
        unique = []
        
        for dialogue in dialogues:
            if by == "conv_id":
                key = dialogue.conv_id
            elif by == "text_hash":
                texts = [turn.text for turn in dialogue.turns]
                key = hash(tuple(texts))
            else:
                raise ValueError(f"Unknown deduplication key: {by}")
            
            if key not in seen:
                seen.add(key)
                unique.append(dialogue)
        
        return unique

