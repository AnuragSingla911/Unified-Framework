"""Extract pairwise features from scored dialogues."""

import json
import numpy as np
from pathlib import Path
from typing import Any
from collections import defaultdict


class PairwiseFeatureExtractor:
    """Extract pairwise comparison features from scored dialogues."""
    
    DIMENSIONS = [
        "relevance",
        "coherence",
        "instruction",
        "factuality",
        "safety",
        "persona_tone",
        "helpfulness",
        "efficiency"
    ]
    
    def __init__(self):
        """Initialize feature extractor."""
        pass
    
    def extract_features_from_files(
        self,
        pairwise_file: Path | str,
        scored_file: Path | str,
        output_file: Path | str,
        drop_ties: bool = True
    ) -> dict[str, Any]:
        """Extract pairwise features from scored dialogues.
        
        Args:
            pairwise_file: Path to pairwise comparison file (train or test split)
            scored_file: Path to scored dialogues file
            output_file: Path to save extracted features
            drop_ties: Whether to drop ties (True) or keep them (False)
        
        Returns:
            Dictionary with extraction statistics
        """
        # Load scored dialogues into lookup
        scores_lookup = self._load_scores(scored_file)
        
        # Load pairwise comparisons
        pairwise_data = []
        with open(pairwise_file, 'r') as f:
            for line in f:
                pairwise_data.append(json.loads(line))
        
        # Extract features
        features = []
        skipped = 0
        
        for item in pairwise_data:
            question_id = item.get("question_id", "unknown")
            model_a = item["model_a"]
            model_b = item["model_b"]
            winner = item["winner"]
            
            # Skip ties if requested
            if drop_ties and winner == "tie":
                skipped += 1
                continue
            
            # Get scores for both models
            # Key format from scorer: f"{question_id}_a" or f"{question_id}_b"
            key_a = f"{question_id}_a"
            key_b = f"{question_id}_b"
            
            if key_a not in scores_lookup or key_b not in scores_lookup:
                skipped += 1
                continue
            
            scores_a = scores_lookup[key_a]
            scores_b = scores_lookup[key_b]
            
            # Compute ΔS = S_a - S_b and collect rationales
            delta_scores = {}
            rationales_a = {}
            rationales_b = {}
            
            for dim in self.DIMENSIONS:
                score_data_a = scores_a.get(dim, {})
                score_data_b = scores_b.get(dim, {})
                
                # Extract mean scores (handle both old format and new format)
                if isinstance(score_data_a, dict):
                    score_a = score_data_a.get("mean", 3.0)
                    rationales_a[dim] = score_data_a.get("rationales", [])
                else:
                    score_a = float(score_data_a) if score_data_a is not None else 3.0
                    rationales_a[dim] = []
                
                if isinstance(score_data_b, dict):
                    score_b = score_data_b.get("mean", 3.0)
                    rationales_b[dim] = score_data_b.get("rationales", [])
                else:
                    score_b = float(score_data_b) if score_data_b is not None else 3.0
                    rationales_b[dim] = []
                
                # Handle None values (abstentions) by using neutral score of 3.0
                if score_a is None:
                    score_a = 3.0
                if score_b is None:
                    score_b = 3.0
                
                delta_scores[dim] = score_a - score_b
            
            # Convert winner to label
            if winner == "model_a":
                label = 1
            elif winner == "model_b":
                label = 0
            else:  # tie
                label = 0.5
            
            # Compute bias-related features
            # Length: difference in character counts (for length bias detection)
            conversation_a = item.get("conversation_a", [])
            conversation_b = item.get("conversation_b", [])
            
            if isinstance(conversation_a, list) and isinstance(conversation_b, list):
                # Sum all text lengths in both conversations
                length_a = sum(len(msg.get("content", "")) for msg in conversation_a)
                length_b = sum(len(msg.get("content", "")) for msg in conversation_b)
                length_diff = float(length_a - length_b)  # Positive if A is longer
            else:
                # Fallback: no length difference
                length_diff = 0.0
            
            # Position: model_a is always position 0, model_b is position 1
            # (arena data has randomized order already)
            position_a = 0
            position_b = 1
            
            # Vendor: extract from model name (simplified)
            vendor_a = model_a.split('-')[0] if '-' in model_a else model_a
            vendor_b = model_b.split('-')[0] if '-' in model_b else model_b
            
            features.append({
                "question_id": question_id,
                "model_a": model_a,
                "model_b": model_b,
                "winner": winner,
                "label": label,
                "delta_scores": delta_scores,
                "scores_a": scores_a,
                "scores_b": scores_b,
                # Rationales for explainability
                "rationales_a": rationales_a,  # {dimension: [list of rationales]}
                "rationales_b": rationales_b,  # {dimension: [list of rationales]}
                # Bias-related metadata
                "length_diff": length_diff,  # length_a - length_b (positive if A longer)
                "position_a": position_a,
                "position_b": position_b,
                "vendor_a": vendor_a,
                "vendor_b": vendor_b
            })
        
        # Save features
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            for feature in features:
                f.write(json.dumps(feature) + '\n')
        
        stats = {
            "total_pairs": len(pairwise_data),
            "extracted_features": len(features),
            "skipped": skipped,
            "drop_ties": drop_ties,
            "output_file": str(output_path)
        }
        
        return stats
    
    def _load_scores(self, scored_file: Path | str) -> dict[str, dict[str, Any]]:
        """Load scored dialogues into lookup dictionary.
        
        Args:
            scored_file: Path to scored dialogues JSONL file
        
        Returns:
            Dictionary mapping conv_id -> {dimension: {mean, rationales, ...}}
            Preserves full score data including rationales for explainability
        """
        scores_lookup = {}
        
        with open(scored_file, 'r') as f:
            for line in f:
                item = json.loads(line)
                conv_id = item["conv_id"]
                model_id = item.get("model_id", "unknown")
                scores = item["scores"]
                
                # Preserve full score data including rationales
                dimension_scores = {}
                for dim, score_data in scores.items():
                    if isinstance(score_data, dict):
                        # Store full score data: mean, rationales, etc.
                        dimension_scores[dim] = {
                            "mean": score_data.get("mean", 3.0),
                            "rationales": score_data.get("rationales", []),
                            "n_judges": score_data.get("n_judges", 0),
                            "se": score_data.get("se", 0.0)
                        }
                    else:
                        # Fallback: just the score value
                        dimension_scores[dim] = {
                            "mean": float(score_data),
                            "rationales": [],
                            "n_judges": 1,
                            "se": 0.0
                        }
                
                # Key: conv_id (which is "{question_id}_a" or "{question_id}_b" from scorer)
                scores_lookup[conv_id] = dimension_scores
        
        return scores_lookup
    
    def load_features_as_arrays(
        self,
        features_file: Path | str
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Load features as numpy arrays for training.
        
        Args:
            features_file: Path to extracted features file
        
        Returns:
            Tuple of (X, y, metadata)
                X: Feature matrix (N x D) of delta scores
                y: Label array (N,) of binary labels
                metadata: List of dicts with question_id, models, etc.
        """
        features = []
        with open(features_file, 'r') as f:
            for line in f:
                features.append(json.loads(line))
        
        # Build arrays
        X = []
        y = []
        metadata = []
        
        for item in features:
            # Feature vector: ΔS
            delta_scores = item["delta_scores"]
            feature_vec = [delta_scores[dim] for dim in self.DIMENSIONS]
            X.append(feature_vec)
            
            # Label
            y.append(item["label"])
            
            # Metadata (including bias-related fields and rationales)
            metadata.append({
                "question_id": item["question_id"],
                "model_a": item["model_a"],
                "model_b": item["model_b"],
                "winner": item["winner"],
                "length_diff": item.get("length_diff", 0),
                "position_a": item.get("position_a", 0),
                "position_b": item.get("position_b", 1),
                "vendor_a": item.get("vendor_a", "unknown"),
                "vendor_b": item.get("vendor_b", "unknown"),
                # Rationales for explainability (preserved through pipeline)
                "rationales_a": item.get("rationales_a", {}),
                "rationales_b": item.get("rationales_b", {}),
                "scores_a": item.get("scores_a", {}),
                "scores_b": item.get("scores_b", {})
            })
        
        return np.array(X), np.array(y), metadata

