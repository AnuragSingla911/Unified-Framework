"""Score Arena pairwise data for weight learning."""

import json
import asyncio
from pathlib import Path
from typing import Any
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from llm_eval.schema import Dialogue, Turn, DimensionScore
from llm_eval.judges.base import BaseJudge
from llm_eval.judges.prompt_builder import DimensionRubric


class ArenaScorer:
    """Score Arena pairwise comparisons with judge panel."""
    
    def __init__(
        self,
        judges: list[BaseJudge],
        dimensions: list[Any],
        console: Console | None = None,
        max_concurrent: int = 5,
        seed: int = 42
    ):
        """Initialize scorer.
        
        Args:
            judges: List of judge instances
            dimensions: List of dimension configs
            console: Rich console for output
            max_concurrent: Maximum concurrent LLM calls
            seed: Random seed for reproducible sampling
        """
        self.judges = judges
        self.dimensions = dimensions
        self.console = console or Console()
        self.max_concurrent = max(1, max_concurrent)
        self.seed = seed
        
        # Build rubrics from dimension configs
        self.rubrics = {}
        for dim_config in dimensions:
            self.rubrics[dim_config.name] = DimensionRubric(
                dimension=dim_config.name,
                description=dim_config.description,
                criteria=dim_config.criteria,
                scale=dim_config.scale,
                few_shot_examples=dim_config.few_shot_examples
            )
    
    async def score_pairwise_file(
        self,
        input_file: Path | str,
        output_file: Path | str,
        sample_size: int | None = None,
        balanced: bool = False
    ) -> dict[str, Any]:
        """Score pairwise comparisons from file.
        
        Args:
            input_file: Path to input pairwise JSONL file
            output_file: Path to save scored results
            sample_size: Optional limit on number of pairs to score
            balanced: If True, ensure equal number of model_a and model_b wins when sampling
        
        Returns:
            Dictionary with scoring statistics
        """
        import random
        random.seed(self.seed)
        
        # First pass: load all data and categorize by winner
        all_data = []
        with open(input_file, 'r') as f:
            for line in f:
                all_data.append(json.loads(line))
        
        # Apply balancing if requested
        if balanced and sample_size:
            # Categorize by winner
            model_a_wins = []
            model_b_wins = []
            ties = []
            
            for item in all_data:
                winner = item.get("winner", "").lower()
                if winner == "model_a":
                    model_a_wins.append(item)
                elif winner == "model_b":
                    model_b_wins.append(item)
                elif winner == "tie":
                    ties.append(item)
            
            # Balance: take equal samples from model_a and model_b wins
            min_wins = min(len(model_a_wins), len(model_b_wins))
            per_class = sample_size // 2
            
            if per_class > min_wins:
                per_class = min_wins
                self.console.print(
                    f"[yellow]Warning: Requested {sample_size // 2} per class, "
                    f"but only {min_wins} available. Using {min_wins} per class.[/yellow]"
                )
            
            # Sample equally from both classes
            random.shuffle(model_a_wins)
            random.shuffle(model_b_wins)
            
            pairwise_data = model_a_wins[:per_class] + model_b_wins[:per_class]
            
            # Optionally add some ties if there's room (for now, skip ties for balance)
            # You can add: pairwise_data.extend(ties[:some_number])
            
            # Re-shuffle to mix A and B wins
            random.shuffle(pairwise_data)
            
            self.console.print(
                f"[cyan]Balanced sampling: {per_class} model_a wins + {per_class} model_b wins = "
                f"{len(pairwise_data)} total pairs[/cyan]"
            )
        elif sample_size:
            # Simple sampling without balancing
            random.shuffle(all_data)
            pairwise_data = all_data[:sample_size]
            self.console.print(f"[cyan]Loaded {len(pairwise_data)} pairwise comparisons (sampled)[/cyan]")
        else:
            # No sampling, use all data
            pairwise_data = all_data
            self.console.print(f"[cyan]Loaded {len(pairwise_data)} pairwise comparisons[/cyan]")
        
        # Score each pair
        scored_results = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=self.console
        ) as progress:
            task = progress.add_task(
                f"Scoring with {len(self.judges)} judges × {len(self.dimensions)} dimensions...",
                total=len(pairwise_data) * 2  # 2 models per pair
            )
            
            for item in pairwise_data:
                try:
                    # Score model_a
                    dialogue_a = self._convert_to_dialogue(
                        item["conversation_a"],
                        conv_id=f"{item['question_id']}_a",
                        model_id=item["model_a"]
                    )
                    scores_a = await self._score_dialogue(dialogue_a)
                    scored_results.append({
                        "conv_id": dialogue_a.conv_id,
                        "question_id": item["question_id"],
                        "model_id": item["model_a"],
                        "scores": scores_a
                    })
                except ValueError as e:
                    self.console.print(f"[red]Error converting dialogue_a for question {item['question_id']}: {e}[/red]")
                    # Skip this pair if dialogue_a is invalid
                    progress.advance(task, 2)  # Skip both model_a and model_b
                    continue
                
                progress.advance(task)
                
                try:
                    # Score model_b
                    dialogue_b = self._convert_to_dialogue(
                        item["conversation_b"],
                        conv_id=f"{item['question_id']}_b",
                        model_id=item["model_b"]
                    )
                    scores_b = await self._score_dialogue(dialogue_b)
                    scored_results.append({
                        "conv_id": dialogue_b.conv_id,
                        "question_id": item["question_id"],
                        "model_id": item["model_b"],
                        "scores": scores_b
                    })
                except ValueError as e:
                    self.console.print(f"[red]Error converting dialogue_b for question {item['question_id']}: {e}[/red]")
                    # Continue even if dialogue_b fails (we already scored dialogue_a)
                
                progress.advance(task)
        
        # Save results
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            for result in scored_results:
                f.write(json.dumps(result) + '\n')
        
        stats = {
            "input_file": str(input_file),
            "output_file": str(output_path),
            "pairs_scored": len(pairwise_data),
            "dialogues_scored": len(scored_results),
            "judges": len(self.judges),
            "dimensions": len(self.dimensions),
            "sample_size": sample_size,
            "balanced": balanced
        }
        
        return stats
    
    def _convert_to_dialogue(
        self,
        conversation: list[dict[str, str]],
        conv_id: str,
        model_id: str
    ) -> Dialogue:
        """Convert Arena conversation format to Dialogue object.
        
        Args:
            conversation: List of messages with 'role' and 'content'
            conv_id: Conversation ID
            model_id: Model ID
        
        Returns:
            Dialogue object
        """
        turns = []
        turn_idx = 0
        for msg in conversation:
            # Skip empty messages
            content = msg.get("content", "").strip()
            if not content:
                continue
            
            # Map 'assistant' role to 'model' for our schema
            speaker = "model" if msg["role"] == "assistant" else msg["role"]
            
            turns.append(Turn(
                conv_id=conv_id,
                turn_index=turn_idx,
                speaker=speaker,
                text=content,
                meta={"model_id": model_id}
            ))
            turn_idx += 1
        
        # Skip dialogues with no valid turns (shouldn't happen with valid MT-Bench data)
        if not turns:
            self.console.print(
                f"[yellow]Warning: Dialogue {conv_id} has no valid turns after filtering empty messages. Skipping.[/yellow]"
            )
            # Return a minimal valid dialogue to avoid crashes, but this shouldn't be used
            # In practice, we should handle this at the caller level
            raise ValueError(f"Dialogue {conv_id} has no valid turns")
        
        return Dialogue(
            conv_id=conv_id,
            turns=turns
        )
    
    async def _score_dialogue(self, dialogue: Dialogue) -> dict[str, Any]:
        """Score a single dialogue across all dimensions with all judges.
        
        Args:
            dialogue: Dialogue to score
        
        Returns:
            Dictionary mapping dimension -> aggregated score with rationale
        """
        # Collect scores from all judges for all dimensions
        all_scores: dict[str, list[DimensionScore]] = {dim.name: [] for dim in self.dimensions}

        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def score_dimension_async(judge: BaseJudge, dim_config: Any) -> DimensionScore:
            dim_name = dim_config.name
            rubric = self.rubrics[dim_name]

            async with semaphore:
                try:
                    return await judge.score_dimension(
                        dialogue=dialogue,
                        dimension=dim_name,
                        rubric=rubric
                    )
                except Exception as e:
                    self.console.print(
                        f"[red]Error scoring {dialogue.conv_id} with {judge.judge_id} on {dim_name}: {e}[/red]"
                    )
                    return DimensionScore(
                        conv_id=dialogue.conv_id,
                        unit="conversation",
                        dimension=dim_name,
                        judge_id=judge.judge_id,
                        raw_score=None,
                        rationale=f"Error: {str(e)[:100]}",
                        abstained=True
                    )

        tasks = [
            asyncio.create_task(score_dimension_async(judge, dim_config))
            for judge in self.judges
            for dim_config in self.dimensions
        ]

        results = await asyncio.gather(*tasks)
        for score in results:
            all_scores[score.dimension].append(score)
 
        # Aggregate scores across judges (panel aggregation)
        aggregated_scores = {}
        for dim_name, scores in all_scores.items():
            aggregated_scores[dim_name] = self._aggregate_scores(scores)
        
        return aggregated_scores
    
    def _aggregate_scores(self, scores: list[DimensionScore]) -> dict[str, Any]:
        """Aggregate scores from multiple judges using winsorized mean.
        
        Args:
            scores: List of DimensionScore from different judges
        
        Returns:
            Dictionary with mean, se, rationales
        """
        import numpy as np
        from scipy.stats import trim_mean
        
        # Extract valid scores (not abstained)
        valid_scores = [s.raw_score for s in scores if not s.abstained and s.raw_score is not None]
        
        if not valid_scores:
            # All judges abstained
            return {
                "mean": None,
                "se": None,
                "n_judges": len(scores),
                "n_abstained": len(scores),
                "rationales": [s.rationale for s in scores if s.rationale]
            }
        
        # Compute winsorized mean (trim 10% from each tail)
        if len(valid_scores) >= 3:
            mean_score = trim_mean(valid_scores, proportiontocut=0.1)
        else:
            mean_score = float(np.mean(valid_scores))
        
        # Standard error
        se = float(np.std(valid_scores) / np.sqrt(len(valid_scores))) if len(valid_scores) > 1 else 0.0
        
        # Collect rationales
        rationales = [s.rationale for s in scores if s.rationale]
        
        return {
            "mean": float(mean_score),
            "se": float(se),
            "n_judges": len(scores),
            "n_abstained": sum(1 for s in scores if s.abstained),
            "rationales": rationales
        }
    
    async def close_judges(self):
        """Close all judges to clean up resources."""
        for judge in self.judges:
            try:
                await judge.close()
            except Exception:
                pass  # Ignore errors during cleanup

