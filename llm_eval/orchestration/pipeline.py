"""Main evaluation pipeline orchestration."""

import asyncio
import json
from pathlib import Path
from typing import Any
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
import pandas as pd

from llm_eval.datasets import (
    JudgeBenchAdapter,
    MultiChallengeAdapter,
    MTBenchAdapter,
    MTBench101Adapter,
    ChatbotArenaAdapter
)
from llm_eval.schema import Dialogue, DimensionScore, JudgeProfile
from llm_eval.judges import (
    OpenAIJudge, 
    AnthropicJudge, 
    MockJudge, 
    FastMockJudge,
    JudgeCalibrator
)
from llm_eval.judges.bias import BiasDetector
from llm_eval.judges.prompt_builder import DimensionRubric
from llm_eval.scoring import ScoreNormalizer, CompositeAggregator, BradleyTerryRanker, BootstrapCI
from llm_eval.analysis import MetaEvaluator, CorrelationAnalyzer, DashboardGenerator
from llm_eval.preprocessing import DialogueFilter, DatasetBalancer
from llm_eval.orchestration.config_loader import ConfigLoader
from llm_eval.orchestration.run_registry import RunRegistry


class EvaluationPipeline:
    """Main pipeline for running end-to-end LLM evaluation."""
    
    ADAPTER_MAP = {
        "judgebench": JudgeBenchAdapter,
        "multichallenge": MultiChallengeAdapter,
        "mt_bench": MTBenchAdapter,
        "mt_bench_101": MTBench101Adapter,
        "arena": ChatbotArenaAdapter
    }
    
    def __init__(
        self,
        config_loader: ConfigLoader,
        run_registry: RunRegistry,
        console: Console | None = None
    ):
        """Initialize pipeline.
        
        Args:
            config_loader: Configuration loader
            run_registry: Run registry
            console: Rich console for output
        """
        self.config_loader = config_loader
        self.run_registry = run_registry
        self.console = console or Console()
    
    async def run_calibration(self, calib_config: Any | None = None, dataset_role: str = "calibration", calibrate_per_dimension: bool = False) -> dict[str, Any]:
        """Run judge calibration using specified dataset role.
        
        Args:
            calib_config: Optional calibration configuration (sampling, overrides, etc.)
            dataset_role: Dataset role to use ("calibration" for JudgeBench, "augmentation" for MultiChallenge)
        
        Returns:
            Dictionary mapping judge_id to JudgeProfile
        """
        self.console.print("[bold blue]Starting judge calibration...[/bold blue]")
        
        # Load datasets by role
        datasets = self.config_loader.load_datasets()
        dataset_configs = [d for d in datasets if d.role == dataset_role]
        
        if not dataset_configs:
            self.console.print(f"[yellow]No dataset with role '{dataset_role}' configured[/yellow]")
            return {}
        
        # Load dialogues
        calibration_dialogues = []
        for ds_config in dataset_configs:
            adapter_cls = self.ADAPTER_MAP.get(ds_config.adapter)
            if adapter_cls:
                adapter = adapter_cls(ds_config.path, **ds_config.params)
                calibration_dialogues.extend(list(adapter.load()))
        
        dataset_name = dataset_configs[0].name if dataset_configs else "unknown"
        self.console.print(f"Loaded {len(calibration_dialogues)} calibration dialogues from {dataset_name}")
        
        # Parse calibration config if provided
        calib_dict = {}
        if calib_config:
            calib_dict = calib_config.model_dump() if hasattr(calib_config, 'model_dump') else calib_config
        
        # Apply sampling if configured
        if calib_dict:
            sample_size = calib_dict.get("calibration", {}).get("sample_size")
            
            if sample_size and len(calibration_dialogues) > sample_size:
                import random
                seed = calib_dict.get("calibration", {}).get("seed", 42)
                
                # Use different offset for different dimensions configs (Phase 2 variants)
                dimensions_config = calib_dict.get("calibration", {}).get("dimensions_config", "")
                if "v1_baseline" in dimensions_config:
                    seed += 100  # Offset for V1
                elif "v2_enhanced" in dimensions_config:
                    seed += 200  # Offset for V2
                elif "v3_fewshot" in dimensions_config:
                    seed += 300  # Offset for V3
                
                random.seed(seed)
                calibration_dialogues = random.sample(calibration_dialogues, sample_size)
                self.console.print(f"  [cyan]Sampled: {sample_size} dialogues (seed: {seed})[/cyan]")
        
        # Load judges (from config if specified)
        if calib_dict:
            judges_config_file = calib_dict.get("calibration", {}).get("judges_config")
            judge_configs = self.config_loader.load_judges(judges_config_file)
        else:
            judge_configs = self.config_loader.load_judges()
        
        judges = self._create_judges(judge_configs)
        
        # Load dimensions (from config if specified for prompt variants)
        if calib_dict:
            dimensions_config_file = calib_dict.get("calibration", {}).get("dimensions_config")
            if dimensions_config_file:
                dimension_configs = self.config_loader.load_dimensions(dimensions_config_file)
            else:
                dimension_configs = self.config_loader.load_dimensions()
        else:
            dimension_configs = self.config_loader.load_dimensions()
        dimensions = [d.name for d in dimension_configs]
        
        # Calibrate each judge
        max_concurrent = calib_dict.get("calibration", {}).get("max_concurrent", 5)
        calibrator = JudgeCalibrator(max_concurrent=max_concurrent)
        profiles = {}
        
        try:
            for judge in judges:
                self.console.print(f"Calibrating {judge.judge_id}...")
                if calibrate_per_dimension:
                    per_dimension = await calibrator.calibrate_judge_per_dimensions(
                        judge, calibration_dialogues, dimensions, dimension_configs  # Use full dialogues
                    )
                    profiles[judge.judge_id] = per_dimension
                    for dim, dim_profile in per_dimension.items():
                        status = "✅ PASSED" if dim_profile['passed_calibration'] else "❌ FAILED"
                        self.console.print(
                            f"  {status} - {dim}: {dim_profile['accuracy']:.2%}, "
                            f"Abstention: {dim_profile['abstention_rate']:.2%}"
                        )
                else: 
                    profile = await calibrator.calibrate_judge(
                        judge, calibration_dialogues, dimensions  # Use full dialogues
                    )
                    profiles[judge.judge_id] = profile
                    
                    status = "✅ PASSED" if profile.passed_calibration else "❌ FAILED"
                    self.console.print(
                        f"  {status} - Accuracy: {profile.accuracy:.2%}, "
                        f"Abstention: {profile.abstention_rate:.2%}"
                    )
        finally:
            # Cleanup: close all judges' HTTP clients
            for judge in judges:
                try:
                    await judge.close()
                except Exception:
                    pass  # Ignore errors during cleanup


        return profiles
    
    async def run_evaluation(self, run_id: str, run_config: Any) -> dict[str, Any]:
        """Run full evaluation pipeline.
        
        Args:
            run_id: Run identifier
            run_config: Run configuration (loaded by caller)
            
        Returns:
            Evaluation results
        """
        results: dict[str, Any] = {"run_id": run_id, "stages": {}}
        
        # Load datasets
        if "load" in run_config.stages:
            self.console.print("[bold]Stage: Load Datasets[/bold]")
            dialogues = await self._load_benchmark_datasets()
            results["stages"]["load"] = {"n_dialogues": len(dialogues)}
        
        # Preprocess
        if "preprocess" in run_config.stages:
            self.console.print("[bold]Stage: Preprocess[/bold]")
            dialogues = self._preprocess_dialogues(dialogues, run_config)
            results["stages"]["preprocess"] = {"n_dialogues": len(dialogues)}
        
        # Judge
        if "judge" in run_config.stages:
            self.console.print("[bold]Stage: Judge Scoring[/bold]")
            scores = await self._judge_dialogues(dialogues, run_config)
            results["stages"]["judge"] = {"n_scores": len(scores)}
            
            # Save scores
            self._save_scores(run_id, scores)
        
        # Normalize
        if "normalize" in run_config.stages:
            self.console.print("[bold]Stage: Normalize Scores[/bold]")
            # Load calibration profiles if available
            profiles_path = Path("runs") / "calibration" / "judge_profiles.json"
            if profiles_path.exists():
                with open(profiles_path, 'r') as f:
                    profiles_data = json.load(f)
                    profiles = [JudgeProfile(**p) for p in profiles_data]
                
                normalizer = ScoreNormalizer()
                normalizer.fit_from_profiles(profiles)
                scores = normalizer.normalize(scores)
        
        # Aggregate
        if "aggregate" in run_config.stages:
            self.console.print("[bold]Stage: Aggregate Scores[/bold]")
            aggregated = self._aggregate_scores(scores)
            results["stages"]["aggregate"] = aggregated
        
        # Bootstrap
        if "bootstrap" in run_config.stages:
            self.console.print("[bold]Stage: Bootstrap CI[/bold]")
            bootstrap_results = self._compute_bootstrap(scores)
            results["stages"]["bootstrap"] = bootstrap_results
        
        # Report
        if "report" in run_config.stages:
            self.console.print("[bold]Stage: Generate Report[/bold]")
            report_path = self._generate_report(run_id, results)
            results["report_path"] = str(report_path)
        
        return results
    
    async def _load_benchmark_datasets(self) -> list[Dialogue]:
        """Load benchmark datasets."""
        datasets = self.config_loader.load_datasets()
        benchmark_configs = [d for d in datasets if d.role == "benchmark"]
        
        dialogues = []
        for ds_config in benchmark_configs:
            adapter_cls = self.ADAPTER_MAP.get(ds_config.adapter)
            if adapter_cls:
                adapter = adapter_cls(ds_config.path, **ds_config.params)
                batch = list(adapter.load())
                dialogues.extend(batch)
                self.console.print(f"  Loaded {len(batch)} from {ds_config.name}")
        
        return dialogues
    
    def _preprocess_dialogues(self, dialogues: list[Dialogue], run_config: Any) -> list[Dialogue]:
        """Apply preprocessing filters."""
        filters = [
            DialogueFilter.by_min_turns(2),
            DialogueFilter.exclude_empty_responses
        ]
        
        filtered = DialogueFilter.apply_filters(dialogues, filters)
        self.console.print(f"  Filtered: {len(dialogues)} → {len(filtered)} dialogues")
        
        # Apply sampling if configured (for quick testing)
        run_config_dict = run_config.model_dump() if hasattr(run_config, 'model_dump') else run_config.__dict__
        sample_size = run_config_dict.get("sample_size")
        
        if sample_size and len(filtered) > sample_size:
            import random
            random.seed(run_config.seed)
            filtered = random.sample(filtered, sample_size)
            self.console.print(f"  [cyan]Sampled: {sample_size} dialogues for testing[/cyan]")
        
        return filtered
    
    async def _judge_dialogues(self, dialogues: list[Dialogue], run_config: Any) -> list[DimensionScore]:
        """Score dialogues across all dimensions and judges."""
        # Get judges config from run config
        judges_config_file = run_config.judging.get("judges_config", None)
        judge_configs = self.config_loader.load_judges(judges_config_file)
        
        # Filter judges based on calibration results (if available)
        judge_configs = self._filter_calibrated_judges(judge_configs, run_config)
        
        judges = self._create_judges(judge_configs)
        
        dimension_configs = self.config_loader.load_dimensions()
        rubrics = [
            DimensionRubric(
                dimension=d.name,
                description=d.description,
                criteria=d.criteria,
                scale=d.scale,
                few_shot_examples=d.few_shot_examples
            )
            for d in dimension_configs
        ]
        
        total_calls = len(dialogues) * len(judges) * len(rubrics)
        self.console.print(f"  Scoring {len(dialogues)} dialogues with {len(judges)} judges across {len(rubrics)} dimensions ({total_calls:,} total evaluations)")
        
        all_scores: list[DimensionScore] = []
        max_concurrent = run_config.judging.get("max_concurrent", 4) or 4
        semaphore = asyncio.Semaphore(max(1, max_concurrent))

        async def score_single(dialogue: Dialogue, judge: Any, rubric: DimensionRubric) -> DimensionScore:
            async with semaphore:
                try:
                    return await judge.score_dimension(dialogue, rubric.dimension, rubric)
                except Exception as e:
                    self.console.print(
                        f"[red]Error scoring {dialogue.conv_id} with {judge.judge_id} on {rubric.dimension}: {e}[/red]"
                    )
                    return DimensionScore(
                        conv_id=dialogue.conv_id,
                        unit="conversation",
                        dimension=rubric.dimension,
                        judge_id=judge.judge_id,
                        raw_score=None,
                        rationale=f"Error: {str(e)[:100]}",
                        abstained=True
                    )

        tasks = [
            asyncio.create_task(score_single(dialogue, judge, rubric))
            for dialogue in dialogues
            for judge in judges
            for rubric in rubrics
        ]

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console
        ) as progress:
            task = progress.add_task(
                f"Scoring {len(dialogues)} dialogues...",
                total=total_calls
            )

            for coro in asyncio.as_completed(tasks):
                score = await coro
                all_scores.append(score)
                progress.advance(task)
 
        self.console.print(f"  Generated {len(all_scores):,} scores")
 
        return all_scores
    
    def _aggregate_scores(self, scores: list[DimensionScore]) -> dict[str, Any]:
        """Aggregate scores into composite rankings."""
        # Group by model and dimension
        from collections import defaultdict
        dimension_scores: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        
        for score in scores:
            if score.raw_score is not None and not score.abstained:
                # Extract model from conv_id or metadata
                model_id = score.conv_id.split("_")[0]  # Simplified
                dimension_scores[model_id][score.dimension].append(score.raw_score)
        
        # Average scores per dimension
        avg_scores = {}
        for model_id, dims in dimension_scores.items():
            avg_scores[model_id] = {
                dim: sum(vals) / len(vals) for dim, vals in dims.items()
            }
        
        # Aggregate
        aggregator = CompositeAggregator(method="equal")
        aggregator.fit(avg_scores)
        aggregated = aggregator.aggregate(avg_scores)
        
        return {
            "rankings": [
                {
                    "model_id": r.model_id,
                    "rank": r.rank,
                    "composite_score": r.composite_score,
                    "dimension_scores": r.dimension_scores
                }
                for r in aggregated
            ],
            "weights": aggregator.get_weights()
        }
    
    def _compute_bootstrap(self, scores: list[DimensionScore]) -> dict[str, Any]:
        """Compute bootstrap confidence intervals."""
        bootstrap = BootstrapCI(n_resamples=100)  # Reduced for speed
        
        # Simplified: compute CI for mean scores
        valid_scores = [s.raw_score for s in scores if s.raw_score is not None]
        
        if len(valid_scores) < 10:
            return {"note": "Insufficient data for bootstrap"}
        
        def mean_fn(data):
            return sum(data) / len(data)
        
        point, lower, upper = bootstrap.compute_ci(valid_scores, mean_fn)
        
        return {
            "mean_score": point,
            "ci_lower": lower,
            "ci_upper": upper
        }
    
    def _generate_report(self, run_id: str, results: dict[str, Any]) -> Path:
        """Generate evaluation report."""
        report_dir = self.run_registry.get_run_dir(run_id) / "report"
        
        # Extract data for dashboard
        aggregated = results["stages"].get("aggregate", {})
        rankings = aggregated.get("rankings", [])
        
        # Build dimension scores matrix
        dimension_scores = {}
        for ranking in rankings:
            dimension_scores[ranking["model_id"]] = ranking["dimension_scores"]
        
        # Generate dashboard
        dashboard = DashboardGenerator(report_dir)
        index_path = dashboard.generate_full_dashboard(
            calibration_data={},
            dimension_scores=dimension_scores,
            rankings=rankings,
            correlation_data={}
        )
        
        self.console.print(f"  Report saved to: {index_path}")
        
        return index_path
    
    def _save_scores(self, run_id: str, scores: list[DimensionScore]) -> None:
        """Save scores to parquet."""
        run_dir = self.run_registry.get_run_dir(run_id)
        
        # Convert to dataframe
        data = []
        for score in scores:
            data.append({
                "conv_id": score.conv_id,
                "dimension": score.dimension,
                "judge_id": score.judge_id,
                "raw_score": score.raw_score,
                "abstained": score.abstained,
                "rationale": score.rationale
            })
        
        df = pd.DataFrame(data)
        output_path = run_dir / "scores.parquet"
        df.to_parquet(output_path, index=False)
        
        self.console.print(f"  Scores saved to: {output_path}")
    
    def _filter_calibrated_judges(self, judge_configs: list[Any], run_config: Any) -> list[Any]:
        """Filter judges based on calibration results.
        
        Args:
            judge_configs: List of all judge configurations
            run_config: Run configuration (to check if filtering is enabled)
        
        Returns:
            Filtered list of judge configurations (only those that passed calibration)
        """
        # Check if we should use calibration filtering
        use_calibration_filter = run_config.judging.get("use_calibration_filter", True)
        
        if not use_calibration_filter:
            return judge_configs
        
        # Load calibration profiles if available
        profiles_path = Path("runs") / "calibration" / "judge_profiles.json"
        
        if not profiles_path.exists():
            self.console.print("  [yellow]⚠️  No calibration profiles found - using all judges[/yellow]")
            self.console.print("  [yellow]   Run 'make calibration' to generate judge profiles[/yellow]")
            return judge_configs
        
        with open(profiles_path, 'r') as f:
            profiles_data = json.load(f)
        
        # Create lookup of passed judges
        passed_judges = {
            p["judge_id"] for p in profiles_data 
            if p.get("passed_calibration", False)
        }
        
        # Filter configurations
        original_count = len(judge_configs)
        filtered_configs = [
            config for config in judge_configs 
            if config.judge_id in passed_judges
        ]
        
        # Report filtering results
        if len(filtered_configs) < original_count:
            failed = [c.judge_id for c in judge_configs if c.judge_id not in passed_judges]
            self.console.print(f"  [yellow]⚠️  Filtered out {len(failed)} judges that failed calibration:[/yellow]")
            for judge_id in failed:
                profile = next((p for p in profiles_data if p["judge_id"] == judge_id), None)
                if profile:
                    acc = profile.get("accuracy", 0) * 100
                    self.console.print(f"     - {judge_id}: {acc:.1f}% accuracy < 60% threshold")
        
        if not filtered_configs:
            self.console.print("  [red]❌ ERROR: No judges passed calibration![/red]")
            self.console.print("  [red]   All judges have < 60% accuracy[/red]")
            self.console.print("  [yellow]   Options:[/yellow]")
            self.console.print("  [yellow]   1. Use different judges (edit configs/judges.yaml)[/yellow]")
            self.console.print("  [yellow]   2. Lower threshold (edit calibration config)[/yellow]")
            self.console.print("  [yellow]   3. Skip filtering (set use_calibration_filter: false)[/yellow]")
            raise ValueError("No judges passed calibration. Cannot proceed with evaluation.")
        
        self.console.print(f"  [green]✅ Using {len(filtered_configs)} calibrated judges:[/green]")
        for config in filtered_configs:
            profile = next((p for p in profiles_data if p["judge_id"] == config.judge_id), None)
            if profile:
                acc = profile.get("accuracy", 0) * 100
                self.console.print(f"     - {config.judge_id}: {acc:.1f}% accuracy")
        
        return filtered_configs
    
    def _create_judges(self, judge_configs: list[Any]) -> list[Any]:
        """Create judge instances from configs."""
        judges = []
        
        for config in judge_configs:
            if config.type == "openai":
                judge = OpenAIJudge(
                    judge_id=config.judge_id,
                    model=config.model,
                    temperature=config.temperature,
                    max_retries=config.max_retries
                )
            elif config.type == "anthropic":
                judge = AnthropicJudge(
                    judge_id=config.judge_id,
                    model=config.model,
                    temperature=config.temperature,
                    max_retries=config.max_retries
                )
            elif config.type == "gemini" or config.type == "google":
                from llm_eval.judges import GeminiJudge
                judge = GeminiJudge(
                    judge_id=config.judge_id,
                    model=config.model,
                    temperature=config.temperature,
                    max_retries=config.max_retries
                )
            elif config.type == "mock":
                judge = MockJudge(
                    judge_id=config.judge_id,
                    behavior=getattr(config, 'behavior', 'deterministic'),
                    seed=getattr(config, 'seed', 42)
                )
                self.console.print(f"[cyan]Using mock judge: {config.judge_id}[/cyan]")
            elif config.type == "fast_mock":
                judge = FastMockJudge(
                    judge_id=config.judge_id,
                    behavior=getattr(config, 'behavior', 'deterministic'),
                    seed=getattr(config, 'seed', 42)
                )
                self.console.print(f"[cyan]Using fast mock judge: {config.judge_id}[/cyan]")
            else:
                self.console.print(f"[yellow]Unknown judge type: {config.type}[/yellow]")
                continue
            
            judges.append(judge)
        
        return judges

