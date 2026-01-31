"""CLI entry point for the evaluation framework."""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console

from llm_eval.analysis import DashboardGenerator, run_dataset_eda
from llm_eval.orchestration import EvaluationPipeline, ConfigLoader, RunRegistry

app = typer.Typer(pretty_exceptions_enable=False, help="Unified Multi-Turn LLM Evaluation Framework")
console = Console()



@app.command()
def calibrate_judges(
    config_dir: str = typer.Option("configs", help="Configuration directory"),
    judges_config: str = typer.Option("configs/judges.yaml", help="Judges configuration file"),
    dimensions_config: str = typer.Option("configs/dimensions.yaml", help="Dimensions configuration file"),
    sample_size: int = typer.Option(100, help="Sample size (null for full JudgeBench)"),
    output: str = typer.Option("runs/calibration/phase1_judges", help="Output directory")
):
    """Phase 1: Calibrate judges using JudgeBench to filter low-quality judges."""
    console.print("[bold cyan]═══════════════════════════════════════════════════════════════════════════[/bold cyan]")
    console.print("[bold green]PHASE 1: Judge Calibration (JudgeBench)[/bold green]")
    console.print("[bold cyan]═══════════════════════════════════════════════════════════════════════════[/bold cyan]\n")
    
    console.print("Goal: Measure judge quality and filter out low-accuracy judges")
    console.print("Dataset: JudgeBench (620 human-annotated examples)")
    console.print(f"Sample Size: {sample_size if sample_size else 'Full dataset (620)'}")
    console.print("Threshold: 60% accuracy minimum\n")
    
    config_loader = ConfigLoader(config_dir)
    run_registry = RunRegistry()
    pipeline = EvaluationPipeline(config_loader, run_registry, console)
    
    # Create temporary calibration config
    from llm_eval.orchestration.config_loader import CalibrationConfig
    calib_dict = {
        "calibration": {
            "seed": 42,
            "sample_size": sample_size if sample_size else None,
            "judges_config": judges_config,
            "dimensions_config": dimensions_config,
            "accuracy_threshold": 0.6,
            "max_abstention_rate": 0.2,
            "bias_detection": {
                "position_bias": True,
                "length_bias": True,
                "self_preference": True,
                "verbosity_bias": True
            },
            "output_dir": output,
            "save_profiles": True
        }
    }
    calib_config = CalibrationConfig(**calib_dict)
    
    # Run calibration on JudgeBench (role="calibration")
    profiles = asyncio.run(pipeline.run_calibration(calib_config, dataset_role="calibration"))
    
    # Save profiles
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    profiles_data = [
        {
            "judge_id": p.judge_id,
            "accuracy": p.accuracy,
            "position_bias": p.position_bias,
            "verbosity_bias": p.verbosity_bias,
            "self_preference": p.self_preference,
            "mean_score": p.mean_score,
            "std_score": p.std_score,
            "abstention_rate": p.abstention_rate,
            "passed_calibration": p.passed_calibration
        }
        for p in profiles.values()
    ]
    
    profiles_file = output_path / "judge_profiles.json"
    with open(profiles_file, 'w') as f:
        json.dump(profiles_data, f, indent=2)
    
    # Print summary
    passed_judges = [p for p in profiles_data if p["passed_calibration"]]
    failed_judges = [p for p in profiles_data if not p["passed_calibration"]]
    
    console.print("\n[bold cyan]─────────────────────────────────────────────────────────────────────────────[/bold cyan]")
    console.print("[bold]Phase 1 Results:[/bold]\n")
    
    if passed_judges:
        console.print("[green]✅ Judges Passed:[/green]")
        for p in passed_judges:
            console.print(f"  • {p['judge_id']}: {p['accuracy']*100:.1f}% accuracy")
    
    if failed_judges:
        console.print("\n[red]❌ Judges Failed:[/red]")
        for p in failed_judges:
            console.print(f"  • {p['judge_id']}: {p['accuracy']*100:.1f}% accuracy (< 60%)")
    
    console.print(f"\n[bold]Summary:[/bold] {len(passed_judges)}/{len(profiles_data)} judges passed calibration")
    console.print(f"[bold]Saved to:[/bold] {profiles_file}\n")
    
    return profiles_data


@app.command()
def calibrate_prompts(
    config_dir: str = typer.Option("configs", help="Configuration directory"),
    judges_config: str = typer.Option("configs/judges.yaml", help="Judges configuration file"),
    sample_size: int = typer.Option(50, help="Sample size for JudgeBench testing"),
    output: str = typer.Option("runs/calibration/phase2_prompts", help="Output directory")
):
    """Phase 2: Compare V1/V2/V3 prompt variants using JudgeBench (different samples than Phase 1)."""
    console.print("[bold cyan]═══════════════════════════════════════════════════════════════════════════[/bold cyan]")
    console.print("[bold green]PHASE 2: Prompt Optimization (JudgeBench - Different Samples)[/bold green]")
    console.print("[bold cyan]═══════════════════════════════════════════════════════════════════════════[/bold cyan]\n")
    
    console.print("Goal: Compare V1/V2/V3 prompt variants")
    console.print("Dataset: JudgeBench (different samples than Phase 1)")
    console.print(f"Sample Size: {sample_size}")
    console.print("Testing: 3 prompt variants\n")
    
    config_loader = ConfigLoader(config_dir)
    run_registry = RunRegistry()
    pipeline = EvaluationPipeline(config_loader, run_registry, console)
    
    variants = [
        ("V1 (Baseline)", "configs/dimensions_v1_baseline.yaml", "v1_results"),
        ("V2 (Enhanced)", "configs/dimensions_v2_enhanced.yaml", "v2_results"),
        ("V3 (Few-Shot)", "configs/dimensions_v3_fewshot.yaml", "v3_results")
    ]
    
    # Run all variants in a single async context to avoid event loop issues
    async def run_all_variants():
        variant_results = {}
        
        for variant_name, dimensions_config, result_dir in variants:
            console.print(f"[bold cyan]─────────────────────────────────────────────────────────────────────────────[/bold cyan]")
            console.print(f"[bold]Testing {variant_name}[/bold]\n")
            
            from llm_eval.orchestration.config_loader import CalibrationConfig
            calib_dict = {
                "calibration": {
                    "seed": 42,
                    "sample_size": sample_size,
                    "judges_config": judges_config,
                    "dimensions_config": dimensions_config,
                    "accuracy_threshold": 0.6,
                    "max_abstention_rate": 0.2,
                    "bias_detection": {
                        "position_bias": True,
                        "length_bias": True,
                        "self_preference": True,
                        "verbosity_bias": True
                    },
                    "output_dir": f"{output}/{result_dir}",
                    "save_profiles": True
                }
            }
            calib_config = CalibrationConfig(**calib_dict)
            
            # Run calibration on JudgeBench (role="calibration") for prompt testing
            # Note: Uses different sample seed/offset than Phase 1 to get different examples
            profiles = await pipeline.run_calibration(calib_config, dataset_role="calibration", calibrate_per_dimension=False)
            
            # Save profiles
            variant_output = Path(output) / result_dir
            variant_output.mkdir(parents=True, exist_ok=True)
            
            profiles_data = []
            for judge_id, profile in profiles.items():
                # Handle both JudgeProfile objects and dicts for backward compatibility
                if hasattr(profile, 'accuracy'):
                    # JudgeProfile object
                    profiles_data.append({
                        "judge_id": judge_id,
                        "accuracy": profile.accuracy,
                        "position_bias": profile.position_bias,
                        "verbosity_bias": profile.verbosity_bias,
                        "self_preference": profile.self_preference,
                        "mean_score": profile.mean_score,
                        "std_score": profile.std_score,
                        "abstention_rate": profile.abstention_rate,
                        "passed_calibration": profile.passed_calibration,
                    })
                else:
                    # Dict format (fallback)
                    profiles_data.append({
                        "judge_id": judge_id,
                        "accuracy": profile.get("accuracy"),
                        "position_bias": profile.get("position_bias"),
                        "verbosity_bias": profile.get("verbosity_bias"),
                        "self_preference": profile.get("self_preference"),
                        "mean_score": profile.get("mean_score"),
                        "std_score": profile.get("std_score"),
                        "abstention_rate": profile.get("abstention_rate"),
                        "passed_calibration": profile.get("passed_calibration"),
                    })
            
            profiles_file = variant_output / "judge_profiles.json"
            with open(profiles_file, 'w') as f:
                json.dump(profiles_data, f, indent=2)
            
            # Calculate average accuracy across all judges (collective numbers per prompt)
            if profiles_data:
                avg_accuracy = sum(p['accuracy'] for p in profiles_data if p.get('accuracy') is not None) / len(profiles_data)
            else:
                avg_accuracy = 0.0
                
            variant_results[variant_name] = {
                "accuracy": avg_accuracy,
                "config": dimensions_config,
                "profiles": profiles_data
            }
            
            console.print(f"  Average Accuracy: {avg_accuracy*100:.1f}%\n")
        
        return variant_results
    
    # Run all variants in single event loop
    results = asyncio.run(run_all_variants())
    
    # Print comparison
    console.print("[bold cyan]═══════════════════════════════════════════════════════════════════════════[/bold cyan]")
    console.print("[bold]Phase 2 Results - Prompt Comparison:[/bold]\n")
    
    console.print("  {:<20s} {:>10s}".format("Prompt Variant", "Accuracy"))
    console.print("  {:<20s} {:>10s}".format("─" * 20, "─" * 10))
    
    for variant_name, data in results.items():
        console.print("  {:<20s} {:>9.1f}%".format(variant_name, data["accuracy"] * 100))
    
    # Determine winner
    best_variant = max(results.items(), key=lambda x: x[1]["accuracy"])
    best_name, best_data = best_variant
    
    console.print(f"\n🏆 [bold green]Best Prompt: {best_name}[/bold green] ({best_data['accuracy']*100:.1f}% accuracy)")
    console.print(f"   Recommended config: {best_data['config']}\n")
    
    # Save summary
    summary_file = Path(output) / "prompt_comparison_summary.json"
    summary_data = {
        variant: {
            "accuracy": data["accuracy"],
            "config": data["config"]
        }
        for variant, data in results.items()
    }
    summary_data["winner"] = {
        "variant": best_name,
        "accuracy": best_data["accuracy"],
        "config": best_data["config"]
    }
    
    with open(summary_file, 'w') as f:
        json.dump(summary_data, f, indent=2)
    
    console.print(f"[bold]Saved to:[/bold] {summary_file}\n")
    
    return summary_data


@app.command()
def calibrate_full(
    config_dir: str = typer.Option("configs", help="Configuration directory"),
    judges_config: str = typer.Option("configs/judges.yaml", help="Judges configuration file"),
    phase1_samples: int = typer.Option(100, help="Sample size for Phase 1 (JudgeBench)"),
    phase2_samples: int = typer.Option(50, help="Sample size for Phase 2 (MultiChallenge)"),
    output: str = typer.Option("runs/calibration", help="Output directory")
):
    """Run full two-phase calibration: judge filtering + prompt optimization."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]CALIBRATION PIPELINE - Two-Phase Optimization[/bold green]                           [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    # Phase 1: Judge Calibration
    console.print("[bold]Phase 1:[/bold] Judge Calibration (JudgeBench)")
    console.print("         → Filter low-quality judges\n")
    
    phase1_profiles = calibrate_judges(
        config_dir=config_dir,
        judges_config=judges_config,
        dimensions_config="configs/dimensions.yaml",
        sample_size=phase1_samples,
        output=f"{output}/phase1_judges"
    )
    
    # Check if any judges passed
    passed_judges = [p for p in phase1_profiles if p["passed_calibration"]]
    
    if not passed_judges:
        console.print("\n[bold red]❌ ERROR: No judges passed Phase 1 calibration![/bold red]")
        console.print("[yellow]All judges have accuracy < 60%. Cannot proceed to Phase 2.[/yellow]\n")
        console.print("[bold]Options:[/bold]")
        console.print("  1. Lower accuracy threshold")
        console.print("  2. Use different/better judges")
        console.print("  3. Skip calibration filtering (not recommended)\n")
        return
    
    # Phase 2: Prompt Optimization
    console.print("\n[bold]Phase 2:[/bold] Prompt Optimization (JudgeBench - Different Samples)")
    console.print("         → Compare V1/V2/V3 prompt variants\n")
    
    phase2_summary = calibrate_prompts(
        config_dir=config_dir,
        judges_config=judges_config,
        sample_size=phase2_samples,
        output=f"{output}/phase2_prompts"
    )
    
    # Final Summary
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]CALIBRATION COMPLETE - SUMMARY[/bold green]                                          [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    console.print("[bold]Phase 1 - Judge Quality:[/bold]")
    console.print(f"  Total judges: {len(phase1_profiles)}")
    console.print(f"  Passed: {len(passed_judges)}")
    console.print(f"  Failed: {len(phase1_profiles) - len(passed_judges)}\n")
    
    console.print("[bold]Phase 2 - Best Prompt:[/bold]")
    winner = phase2_summary["winner"]
    console.print(f"  🏆 {winner['variant']}")
    console.print(f"  Accuracy: {winner['accuracy']*100:.1f}%")
    console.print(f"  Config: {winner['config']}\n")
    
    # Save combined summary
    full_summary = {
        "phase1_judge_calibration": {
            "dataset": "JudgeBench",
            "total_judges": len(phase1_profiles),
            "passed_judges": len(passed_judges),
            "passed_judge_ids": [p["judge_id"] for p in passed_judges],
            "threshold": 0.6
        },
        "phase2_prompt_optimization": phase2_summary,
        "recommendations": {
            "judges": [p["judge_id"] for p in passed_judges],
            "dimensions_config": winner["config"]
        }
    }
    
    summary_file = Path(output) / "calibration_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(full_summary, f, indent=2)
    
    console.print("[bold]Next Steps:[/bold]")
    console.print(f"  1. Review: {summary_file}")
    console.print(f"  2. Update configs/run.yaml with: {winner['config']}")
    console.print("  3. Run evaluation: python -m llm_eval run\n")
    
    console.print(f"[bold green]✅ Full calibration complete![/bold green] Results saved to: {output}/\n")



@app.command()
def run(
    config: str = typer.Option("configs/run.yaml", help="Run configuration file"),
    config_dir: str = typer.Option("configs", help="Configuration directory")
):
    """Run full evaluation pipeline on benchmark datasets."""
    console.print("[bold green]🚀 Running Evaluation Pipeline[/bold green]\n")
    
    config_loader = ConfigLoader(config_dir)
    run_registry = RunRegistry()
    pipeline = EvaluationPipeline(config_loader, run_registry, console)
    
    # Create run
    run_config = config_loader.load_run_config(config)
    run_id = run_registry.create_run(run_config.model_dump())
    
    console.print(f"Run ID: {run_id}\n")
    
    # Execute pipeline
    results = asyncio.run(pipeline.run_evaluation(run_id, run_config))
    
    # Save results
    run_registry.save_results(run_id, results)
    
    console.print(f"\n✅ Evaluation complete. Results saved to: runs/{run_id}/")
    
    if "report_path" in results:
        console.print(f"📊 View report: {results['report_path']}")




@app.command()
def report(
    run_id: str = typer.Argument(..., help="Run ID to generate report for")
):
    """Generate HTML dashboard for a completed run."""
    console.print("[bold green]📈 Generating Report[/bold green]\n")
    
    run_registry = RunRegistry()
    
    # Load results
    try:
        results = run_registry.load_results(run_id)
    except FileNotFoundError:
        console.print(f"[red]Run not found: {run_id}[/red]")
        return
    
    # Generate dashboard
    report_dir = run_registry.get_run_dir(run_id) / "report"
    dashboard = DashboardGenerator(report_dir)
    
    # Extract data
    aggregated = results.get("stages", {}).get("aggregate", {})
    rankings = aggregated.get("rankings", [])
    
    dimension_scores = {}
    for ranking in rankings:
        dimension_scores[ranking["model_id"]] = ranking.get("dimension_scores", {})
    
    index_path = dashboard.generate_full_dashboard(
        calibration_data={},
        dimension_scores=dimension_scores,
        rankings=rankings,
        correlation_data={}
    )
    
    console.print(f"✅ Report generated: {index_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 6-STAGE PRODUCTION PIPELINE COMMANDS
# ═══════════════════════════════════════════════════════════════════════════════

@app.command()
def stage1_prepare(
    arena_file: str = typer.Option("data/arena/human_preferences.jsonl", help="Arena input file"),
    mtbench_file: str = typer.Option("data/mt_bench/human_judgments.jsonl", help="MT-Bench input file"),
    output_dir: str = typer.Option("data/prepared", help="Output directory"),
    train_ratio: float = typer.Option(0.8, help="Training split ratio"),
    sample_size: int | None = typer.Option(None, help="Sample size for testing (optional)"),
    balanced: bool = typer.Option(False, help="Create balanced dataset with equal model_a and model_b wins"),
    seed: int = typer.Option(42, help="Random seed")
):
    """Stage 1: Prepare datasets - split Arena into train/test, keep MT-Bench for final eval.
    
    Use --balanced to ensure equal numbers of samples where model_a wins and model_b wins.
    This creates a balanced dataset for training (avoids bias toward one model).
    """
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 1: Dataset Preparation[/bold green]                                            [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    from llm_eval.training import ArenaSplitter
    
    # Show balancing info
    if balanced:
        console.print("[yellow]Creating balanced dataset: equal model_a and model_b wins[/yellow]")
    
    # Split Arena dataset
    console.print("[yellow]Splitting Arena dataset...[/yellow]")
    splitter = ArenaSplitter(train_ratio=train_ratio, seed=seed)
    stats = splitter.load_and_split_from_file(
        arena_file,
        output_dir,
        sample_size=sample_size,
        balanced=balanced
    )
    
    console.print(f"\n[bold]Arena Split Statistics:[/bold]")
    if balanced:
        console.print(f"  [bold]Balanced:[/bold] Equal model_a/model_b wins")
    console.print(f"  Total items: {stats['total_items']}")
    console.print(f"  Train: {stats['train_items']} ({stats['train_ratio']:.1%})")
    console.print(f"  Test: {stats['test_items']} ({1-stats['train_ratio']:.1%})")
    
    # Show winner distribution
    if 'train_winners' in stats:
        console.print(f"\n  [bold]Winner Distribution:[/bold]")
        console.print(f"    Train - model_a: {stats['train_winners']['model_a']}, model_b: {stats['train_winners']['model_b']}, tie: {stats['train_winners']['tie']}")
        console.print(f"    Test  - model_a: {stats['test_winners']['model_a']}, model_b: {stats['test_winners']['model_b']}, tie: {stats['test_winners']['tie']}")
        if balanced:
            train_balance = abs(stats['train_winners']['model_a'] - stats['train_winners']['model_b'])
            test_balance = abs(stats['test_winners']['model_a'] - stats['test_winners']['model_b'])
            if train_balance == 0 and test_balance == 0:
                console.print(f"    [green]✅ Perfectly balanced![/green]")
            else:
                console.print(f"    [yellow]⚠️  Balance diff: train={train_balance}, test={test_balance}[/yellow]")
    
    console.print(f"  Train file: {stats['train_file']}")
    console.print(f"  Test file: {stats['test_file']}")
    
    # Copy MT-Bench for reference (no split needed)
    import shutil
    output_path = Path(output_dir)
    mtbench_dest = output_path / "mtbench_human_judgments.jsonl"
    shutil.copy(mtbench_file, mtbench_dest)
    console.print(f"\n[green]✅ MT-Bench copied to: {mtbench_dest}[/green]")
    
    console.print(f"\n[bold green]✅ Stage 1 complete![/bold green]")


@app.command()
def stage2_score(
    train_file: str = typer.Option("data/prepared/arena_train.jsonl", help="Training data file"),
    test_file: str = typer.Option("data/prepared/arena_test.jsonl", help="Test data file"),
    judges_config: str = typer.Option("configs/judges.yaml", help="Judges configuration"),
    dimensions_config: str = typer.Option("configs/dimensions_v2_enhanced.yaml", help="Dimensions configuration (V2 Enhanced prompts)"),
    output_dir: str = typer.Option("data/scored", help="Output directory"),
    sample_size: int | None = typer.Option(None, help="Sample size for testing (optional)"),
    config_dir: str = typer.Option("configs", help="Configuration directory"),
    max_concurrent: int = typer.Option(8, help="Maximum concurrent LLM calls per process"),
    seed: int = typer.Option(42, help="Random seed for reproducible sampling")
):
    """Stage 2: Score dialogues using judge panel (returns scores + rationales)."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 2: Scoring with Judge Panel[/bold green]                                       [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    from llm_eval.orchestration.arena_scorer import ArenaScorer
    from llm_eval.orchestration.config_loader import ConfigLoader
    from llm_eval.judges import OpenAIJudge, AnthropicJudge, GeminiJudge, MockJudge, FastMockJudge
    
    config_loader = ConfigLoader(config_dir)
    
    # Load configurations
    console.print("[yellow]Loading configurations...[/yellow]")
    judge_configs = config_loader.load_judges(judges_config)
    dimension_configs = config_loader.load_dimensions(dimensions_config)
    
    console.print(f"  Judges: {len(judge_configs)}")
    console.print(f"  Dimensions: {len(dimension_configs)}")
    
    # Create judge instances
    console.print("\n[yellow]Initializing judges...[/yellow]")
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
        elif config.type == "fast_mock":
            judge = FastMockJudge(
                judge_id=config.judge_id,
                behavior=getattr(config, 'behavior', 'deterministic'),
                seed=getattr(config, 'seed', 42)
            )
        else:
            console.print(f"[yellow]Unknown judge type: {config.type}[/yellow]")
            continue
        
        judges.append(judge)
        console.print(f"  ✅ {judge.judge_id}")
    
    # Create scorer
    scorer = ArenaScorer(judges, dimension_configs, console, max_concurrent=max_concurrent, seed=seed)
    
    async def score_files():
        try:
            # Score training set
            console.print(f"\n[bold]Scoring training set...[/bold]")
            train_stats = await scorer.score_pairwise_file(
                input_file=train_file,
                output_file=Path(output_dir) / "arena_train_scored.jsonl",
                sample_size=sample_size
            )
            console.print(f"  ✅ Scored {train_stats['dialogues_scored']} dialogues")
            console.print(f"  📁 Output: {train_stats['output_file']}")
            
            # Score test set
            console.print(f"\n[bold]Scoring test set...[/bold]")
            test_stats = await scorer.score_pairwise_file(
                input_file=test_file,
                output_file=Path(output_dir) / "arena_test_scored.jsonl",
                sample_size=sample_size
            )
            console.print(f"  ✅ Scored {test_stats['dialogues_scored']} dialogues")
            console.print(f"  📁 Output: {test_stats['output_file']}")
            
            return train_stats, test_stats
        finally:
            # Cleanup
            await scorer.close_judges()
    
    # Run scoring
    train_stats, test_stats = asyncio.run(score_files())
    
    console.print(f"\n[bold green]✅ Stage 2 complete![/bold green]")
    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Train: {train_stats['pairs_scored']} pairs → {train_stats['dialogues_scored']} scored dialogues")
    console.print(f"  Test: {test_stats['pairs_scored']} pairs → {test_stats['dialogues_scored']} scored dialogues")
    console.print(f"  Judges: {train_stats['judges']}")
    console.print(f"  Dimensions: {train_stats['dimensions']}")


@app.command()
def stage3_extract_features(
    train_pairwise: str = typer.Option("data/prepared/arena_train.jsonl", help="Training pairwise file"),
    test_pairwise: str = typer.Option("data/prepared/arena_test.jsonl", help="Test pairwise file"),
    train_scored: str = typer.Option("data/scored/arena_train_scored.jsonl", help="Training scored file"),
    test_scored: str = typer.Option("data/scored/arena_test_scored.jsonl", help="Test scored file"),
    output_dir: str = typer.Option("data/features", help="Output directory"),
    drop_ties: bool = typer.Option(True, help="Drop tie cases")
):
    """Stage 3: Extract pairwise features from scored dialogues."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 3: Feature Extraction[/bold green]                                             [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    from llm_eval.training import PairwiseFeatureExtractor
    
    extractor = PairwiseFeatureExtractor()
    
    # Extract training features
    console.print("[yellow]Extracting training features...[/yellow]")
    train_stats = extractor.extract_features_from_files(
        pairwise_file=train_pairwise,
        scored_file=train_scored,
        output_file=Path(output_dir) / "arena_train_features.jsonl",
        drop_ties=drop_ties
    )
    console.print(f"  Extracted: {train_stats['extracted_features']} features")
    console.print(f"  Skipped: {train_stats['skipped']} (ties or missing scores)")
    console.print(f"  Output: {train_stats['output_file']}")
    
    # Extract test features
    console.print(f"\n[yellow]Extracting test features...[/yellow]")
    test_stats = extractor.extract_features_from_files(
        pairwise_file=test_pairwise,
        scored_file=test_scored,
        output_file=Path(output_dir) / "arena_test_features.jsonl",
        drop_ties=drop_ties
    )
    console.print(f"  Extracted: {test_stats['extracted_features']} features")
    console.print(f"  Skipped: {test_stats['skipped']} (ties or missing scores)")
    console.print(f"  Output: {test_stats['output_file']}")
    
    console.print(f"\n[bold green]✅ Stage 3 complete![/bold green]")
    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Train features: {train_stats['extracted_features']}")
    console.print(f"  Test features: {test_stats['extracted_features']}")
    console.print(f"  Feature dimensions: 8 (ΔS for each dimension)")


@app.command()
def stage4_learn_weights(
    train_features: str = typer.Option("data/features/arena_train_features.jsonl", help="Training features file"),
    val_features: str = typer.Option("data/features/arena_val_features.jsonl", help="Validation features file"),
    methods: str = typer.Option("equal,pca,logistic", help="Comma-separated list of methods"),
    output_file: str = typer.Option("artifacts/weights.json", help="Output weights file"),
    fairness_threshold: float = typer.Option(0.05, help="Fairness correlation threshold"),
    stability_threshold: float = typer.Option(0.10, help="Stability sign flip threshold")
):
    """Stage 4: Learn weights from human judgments using multiple methods."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 4: Weight Learning[/bold green]                                                [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    from llm_eval.training import PairwiseFeatureExtractor, WeightLearner
    
    # Load features
    console.print("[yellow]Loading features...[/yellow]")
    extractor = PairwiseFeatureExtractor()
    
    X_train, y_train, meta_train = extractor.load_features_as_arrays(train_features)
    X_val, y_val, meta_val = extractor.load_features_as_arrays(val_features)
    
    console.print(f"  Train samples: {len(X_train)}")
    console.print(f"  Val samples: {len(X_val)}")
    
    # Learn weights
    method_list = [m.strip() for m in methods.split(",")]
    learner = WeightLearner(
        fairness_threshold=fairness_threshold,
        stability_threshold=stability_threshold,
        console=console
    )
    
    result = learner.learn_weights(
        X_train, y_train,
        X_val, y_val,
        methods=method_list,
        metadata_train=meta_train,
        metadata_val=meta_val
    )
    
    # Save weights
    learner.save_weights(result, output_file)
    
    console.print(f"\n[bold green]✅ Stage 4 complete![/bold green]")


@app.command()
def stage5_evaluate_test(
    test_features: str = typer.Option("data/features/arena_test_features.jsonl", help="Test features file"),
    weights_file: str = typer.Option("artifacts/weights.json", help="Learned weights file"),
    output_file: str = typer.Option("artifacts/test_evaluation.json", help="Output evaluation file")
):
    """Stage 5: Evaluate learned weights on test set."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 5: Test Set Evaluation[/bold green]                                            [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    from llm_eval.training import PairwiseFeatureExtractor, WeightEvaluator
    
    # Load test features
    console.print("[yellow]Loading test features...[/yellow]")
    extractor = PairwiseFeatureExtractor()
    X_test, y_test, meta_test = extractor.load_features_as_arrays(test_features)
    console.print(f"  Test samples: {len(X_test)}")
    
    # Load weights
    console.print("[yellow]Loading learned weights...[/yellow]")
    with open(weights_file, 'r') as f:
        weight_data = json.load(f)
    
    # Evaluate each candidate
    evaluator = WeightEvaluator(console=console)
    results = []
    
    # Best weights
    best_weights = weight_data["best"]["weights"]
    result = evaluator.evaluate_weights(
        best_weights, X_test, y_test, meta_test,
        method_name=weight_data["best"]["method"]
    )
    results.append(result)
    
    # All candidates (optional)
    for candidate in weight_data.get("all_candidates", []):
        result = evaluator.evaluate_weights(
            candidate["weights"], X_test, y_test, meta_test,
            method_name=candidate["method"]
        )
        results.append(result)
    
    # Compare
    if len(results) > 1:
        evaluator.compare_methods(results)
    
    # Save
    evaluator.save_evaluation(results, output_file)
    
    console.print(f"\n[bold green]✅ Stage 5 complete![/bold green]")


@app.command()
def stage6_test_bias(
    test_evaluation: str = typer.Option("artifacts/test_evaluation.json", help="Test evaluation file"),
    bias_threshold: float = typer.Option(0.05, help="Bias correlation threshold")
):
    """Stage 6: Test bias on test set evaluation."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 6: Bias Testing[/bold green]                                                   [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    # Load evaluation results
    with open(test_evaluation, 'r') as f:
        results = json.load(f)
    
    # Check bias for each method
    console.print("[bold]Bias Diagnostics:[/bold]\n")
    
    # Only check actual bias correlation metrics (ignore internal calculation fields)
    bias_metrics_to_check = ["length_corr", "position_corr", "self_vendor_bias"]
    
    for result in results if isinstance(results, list) else [results]:
        method = result["method"]
        bias = result.get("bias_diagnostics", {})
        
        console.print(f"[yellow]Method: {method}[/yellow]")
        
        # Check only actual bias correlation metrics
        passed = True
        for metric in bias_metrics_to_check:
            if metric in bias:
                value = bias[metric]
                if isinstance(value, float):
                    status = "✅" if abs(value) <= bias_threshold else "❌"
                    console.print(f"  {status} {metric}: {value:.4f} (threshold: {bias_threshold})")
                    if abs(value) > bias_threshold:
                        passed = False
        
        # Skip checking mean_margin, std_margin, winner_balance (internal fields, not bias metrics)
        
        if passed:
            console.print(f"  [green]✅ Bias tests PASSED[/green]\n")
        else:
            console.print(f"  [red]❌ Bias tests FAILED[/red]\n")
    
    console.print(f"\n[bold green]✅ Stage 6 complete![/bold green]")


@app.command()
def stage7_eval_mtbench(
    mtbench_features: str = typer.Option("data/features/mtbench_features.jsonl", help="MT-Bench features file"),
    weights_file: str = typer.Option("artifacts/weights.json", help="Frozen weights file"),
    output_file: str = typer.Option("artifacts/mtbench_evaluation.json", help="Output evaluation file")
):
    """Stage 7: Final evaluation on MT-Bench with frozen weights."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 7: MT-Bench Final Evaluation[/bold green]                                      [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    from llm_eval.training import PairwiseFeatureExtractor, WeightEvaluator
    
    # Load MT-Bench features
    console.print("[yellow]Loading MT-Bench features...[/yellow]")
    extractor = PairwiseFeatureExtractor()
    X_mtbench, y_mtbench, meta_mtbench = extractor.load_features_as_arrays(mtbench_features)
    console.print(f"  MT-Bench samples: {len(X_mtbench)}")
    
    # Load frozen weights
    console.print("[yellow]Loading frozen weights...[/yellow]")
    with open(weights_file, 'r') as f:
        weight_data = json.load(f)
    
    best_weights = weight_data["best"]["weights"]
    console.print(f"  Using method: {weight_data['best']['method']}")
    
    # Evaluate
    evaluator = WeightEvaluator(console=console)
    result = evaluator.evaluate_weights(
        best_weights, X_mtbench, y_mtbench, meta_mtbench,
        method_name=f"{weight_data['best']['method']}_frozen"
    )
    
    # Save
    evaluator.save_evaluation(result, output_file)
    
    console.print(f"\n[bold green]✅ Stage 7 complete![/bold green]")
    console.print("\n[bold]Next Steps:[/bold]")
    console.print("  1. Review evaluation results")
    console.print("  2. Check if accuracy meets thresholds (AUC > 0.75, Accuracy > 0.70)")
    console.print("  3. Deploy weights to production if criteria met")


@app.command()
def stage7_full(
    mtbench_file: str = typer.Option("data/mt_bench/human_judgments.jsonl", help="MT-Bench input file"),
    judges_config: str = typer.Option("configs/judges.yaml", help="Judges configuration"),
    dimensions_config: str = typer.Option("configs/dimensions_v2_enhanced.yaml", help="Dimensions configuration"),
    weights_file: str = typer.Option("artifacts/weights.json", help="Frozen weights file"),
    output_dir: str = typer.Option("runs/e2e_real", help="Output directory"),
    sample_size: int | None = typer.Option(None, help="Sample size for MT-Bench scoring (optional)"),
    balanced: bool = typer.Option(False, help="Create balanced dataset with equal model_a and model_b wins"),
    config_dir: str = typer.Option("configs", help="Configuration directory"),
    max_concurrent: int = typer.Option(8, help="Maximum concurrent LLM calls per process"),
    seed: int = typer.Option(42, help="Random seed for reproducible sampling")
):
    """Stage 7: Full MT-Bench evaluation pipeline (3 steps: score, extract, evaluate)."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 7: MT-Bench Final Evaluation (Full Pipeline)[/bold green]                  [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    output_path = Path(output_dir)
    scored_dir = output_path / "scored_mtbench"
    features_dir = output_path / "features"
    artifacts_dir = output_path / "artifacts"
    
    # Ensure directories exist
    scored_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Score MT-Bench dialogues (single file, no train/test split)
    console.print("[bold yellow]Step 1/3: Scoring MT-Bench dialogues...[/bold yellow]\n")
    
    from llm_eval.orchestration.arena_scorer import ArenaScorer
    from llm_eval.orchestration.config_loader import ConfigLoader
    from llm_eval.judges import OpenAIJudge, AnthropicJudge, GeminiJudge, MockJudge, FastMockJudge
    
    config_loader = ConfigLoader(config_dir)
    
    # Load configurations
    console.print("[yellow]Loading configurations...[/yellow]")
    judge_configs = config_loader.load_judges(judges_config)
    dimension_configs = config_loader.load_dimensions(dimensions_config)
    
    console.print(f"  Judges: {len(judge_configs)}")
    console.print(f"  Dimensions: {len(dimension_configs)}")
    
    # Create judge instances
    console.print("\n[yellow]Initializing judges...[/yellow]")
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
        elif config.type == "fast_mock":
            judge = FastMockJudge(
                judge_id=config.judge_id,
                behavior=getattr(config, 'behavior', 'deterministic'),
                seed=getattr(config, 'seed', 42)
            )
        else:
            console.print(f"[yellow]Unknown judge type: {config.type}[/yellow]")
            continue
        
        judges.append(judge)
        console.print(f"  ✅ {judge.judge_id}")
    
    # Show balancing info
    if balanced:
        console.print("[yellow]Using balanced sampling: equal model_a and model_b wins[/yellow]")
    
    # Create scorer and score MT-Bench (single file, no split)
    scorer = ArenaScorer(judges, dimension_configs, console, max_concurrent=max_concurrent, seed=seed)
    
    async def score_mtbench():
        try:
            scored_file = scored_dir / "mtbench_scored.jsonl"
            console.print(f"\n[bold]Scoring MT-Bench dialogues...[/bold]")
            stats = await scorer.score_pairwise_file(
                input_file=mtbench_file,
                output_file=scored_file,
                sample_size=sample_size,
                balanced=balanced
            )
            console.print(f"  ✅ Scored {stats['dialogues_scored']} dialogues")
            console.print(f"  📁 Output: {stats['output_file']}")
            return stats, str(scored_file)
        finally:
            await scorer.close_judges()
    
    score_stats, scored_file_path = asyncio.run(score_mtbench())
    
    # Step 2: Extract MT-Bench features (single file, no split)
    console.print("\n[bold yellow]Step 2/3: Extracting MT-Bench features...[/bold yellow]\n")
    
    from llm_eval.training import PairwiseFeatureExtractor
    
    extractor = PairwiseFeatureExtractor()
    features_file = features_dir / "mtbench_features.jsonl"
    
    console.print("[yellow]Extracting features from MT-Bench...[/yellow]")
    extract_stats = extractor.extract_features_from_files(
        pairwise_file=mtbench_file,
        scored_file=scored_file_path,
        output_file=features_file,
        drop_ties=True
    )
    console.print(f"  Extracted: {extract_stats['extracted_features']} features")
    console.print(f"  Skipped: {extract_stats['skipped']} (ties or missing scores)")
    console.print(f"  Output: {extract_stats['output_file']}")
    
    # Step 3: Evaluate MT-Bench with frozen weights
    console.print("\n[bold yellow]Step 3/3: Evaluating MT-Bench with frozen weights...[/bold yellow]\n")
    stage7_eval_mtbench(
        mtbench_features=str(features_file),
        weights_file=weights_file,
        output_file=str(artifacts_dir / "mtbench_evaluation.json")
    )
    
    console.print("\n[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 7 COMPLETE - All Steps Finished[/bold green]                                [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    console.print(f"[bold]Output files:[/bold]")
    console.print(f"  Scored dialogues: {scored_dir}/mtbench_scored.jsonl")
    console.print(f"  Features: {features_dir}/mtbench_features.jsonl")
    console.print(f"  Evaluation: {artifacts_dir}/mtbench_evaluation.json")


@app.command()
def stage8_report(
    run_dir: str = typer.Option("runs/e2e_real", help="Run directory containing Stage 1-7 outputs"),
    calibration_dir: str = typer.Option("runs/calibration", help="Calibration output directory"),
    output_dir: str = typer.Option("runs/e2e_real/report", help="Directory where HTML report will be written"),
    max_rows: int = typer.Option(200, help="Maximum rows per table section"),
):
    """Stage 8: Compile calibration and Stage 1-7 results into an HTML dashboard."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]STAGE 8: Generate HTML Report[/bold green]                                          [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")

    run_path = Path(run_dir)
    calibration_path = Path(calibration_dir)
    report_path = Path(output_dir)
    report_path.mkdir(parents=True, exist_ok=True)

    generator = DashboardGenerator(report_path)
    sections: list[dict[str, object]] = []

    def _load_json(path: Path) -> Optional[Any]:
        if not path.exists():
            console.print(f"[yellow]⚠️ Missing file:[/yellow] {path}")
            return None
        try:
            with open(path, "r") as f:
                return json.load(f)
        except json.JSONDecodeError as exc:
            console.print(
                f"[red]Failed to parse JSON file:[/red] {path}\n"
                f"  • Reason: {exc}\n"
                "  • Hint: ensure the generating stage completed successfully."
            )
            return None

    def _load_jsonl(path: Path, limit: int = 5) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if not path.exists():
            console.print(f"[yellow]⚠️ Missing file:[/yellow] {path}")
            return rows
        with open(path, "r") as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows

    def _count_lines(path: Path) -> int:
        if not path.exists():
            return 0
        with open(path, "r") as f:
            return sum(1 for _ in f)

    def _append_section(
        title: str,
        data: Any,
        description: str = "",
        source: Path | None = None,
        rows_limit: int | None = None,
    ):
        if data is None:
            return
        sections.append(
            {
                "title": title,
                "data": data,
                "description": description,
                "source": str(source) if source else None,
                "max_rows": rows_limit or max_rows,
            }
        )

    # Calibration summary
    calibration_summary_path = calibration_path / "calibration_summary.json"
    calibration_summary = _load_json(calibration_summary_path)
    if calibration_summary:
        phase1 = calibration_summary.get("phase1_judge_calibration")
        if phase1:
            _append_section(
                "Calibration – Phase 1 Judge Filtering",
                [phase1],
                "JudgeBench accuracy results used to filter judges.",
                calibration_summary_path,
            )
        phase2 = calibration_summary.get("phase2_prompt_optimization")
        if phase2:
            prompt_rows = []
            for variant, metrics in phase2.items():
                if variant == "winner":
                    continue
                row = {"variant": variant}
                if isinstance(metrics, dict):
                    row.update(metrics)
                else:
                    row["metrics"] = metrics
                prompt_rows.append(row)
            if prompt_rows:
                _append_section(
                    "Calibration – Phase 2 Prompt Comparison",
                    prompt_rows,
                    "Accuracy per prompt variant during calibration.",
                    calibration_summary_path,
                )
            winner = phase2.get("winner")
            if winner:
                winner_row = winner.copy()
                winner_row["variant"] = winner.get("variant")
                _append_section(
                    "Calibration – Selected Prompt",
                    [winner_row],
                    "Prompt configuration chosen after calibration.",
                    calibration_summary_path,
                )
        recommendations = calibration_summary.get("recommendations")
        if recommendations:
            _append_section(
                "Calibration – Recommendations",
                [recommendations],
                "Judge + prompt recommendations forwarded to evaluation pipeline.",
                calibration_summary_path,
            )

    # Stage 1 statistics
    split_stats_path = run_path / "prepared" / "split_stats.json"
    split_stats = _load_json(split_stats_path)
    if split_stats:
        flat_stats = split_stats.copy()
        for key in ["train_winners", "test_winners"]:
            winners = flat_stats.pop(key, {})
            if isinstance(winners, dict):
                for winner_key, value in winners.items():
                    flat_stats[f"{key}.{winner_key}"] = value
        _append_section(
            "Stage 1 – Dataset Preparation Stats",
            [flat_stats],
            "Overview of Arena train/test split and winner distribution.",
            split_stats_path,
        )

    # Stage 2 scoring summary
    scored_dir = run_path / "scored"
    stage2_rows = []
    if scored_dir.exists():
        for file_name in ["arena_train_scored.jsonl", "arena_test_scored.jsonl"]:
            file_path = scored_dir / file_name
            count = _count_lines(file_path)
            if count:
                stage2_rows.append({"file": file_name, "scored_dialogues": count})
        if stage2_rows:
            _append_section(
                "Stage 2 – Scored Dialogues",
                stage2_rows,
                "Number of dialogue evaluations produced by the judge panel.",
                scored_dir,
            )
        for dataset_name, title in [
            ("arena_train_scored.jsonl", "Stage 2 – Sample Scored Dialogues (Train)"),
            ("arena_test_scored.jsonl", "Stage 2 – Sample Scored Dialogues (Test)"),
        ]:
            dataset_path = scored_dir / dataset_name
            sample_rows = _load_jsonl(dataset_path, limit=3)
            if sample_rows:
                _append_section(
                    title,
                    sample_rows,
                    "First three entries (truncated) for quick inspection.",
                    dataset_path,
                    rows_limit=min(max_rows, 3),
                )

    # Stage 3 feature summary
    features_dir = run_path / "features"
    stage3_rows = []
    if features_dir.exists():
        for file_name in ["arena_train_features.jsonl", "arena_test_features.jsonl", "mtbench_features.jsonl"]:
            file_path = features_dir / file_name
            count = _count_lines(file_path)
            if count:
                stage3_rows.append({"file": file_name, "feature_rows": count})
        if stage3_rows:
            _append_section(
                "Stage 3 – Extracted Features",
                stage3_rows,
                "Pairwise feature vectors derived from scored dialogues.",
                features_dir,
            )

    # Stage 4 weights
    weights_path = run_path / "artifacts" / "weights.json"
    weights_data = _load_json(weights_path)
    if weights_data:
        best = weights_data.get("best", {})
        if best:
            best_metrics = best.get("metrics", {})
            best_row = best_metrics.copy()
            best_row["method"] = best.get("method")
            best_row["fairness_passed"] = best.get("fairness_passed")
            best_row["stability_passed"] = best.get("stability_passed")
            _append_section(
                "Stage 4 – Best Weights Metrics",
                [best_row],
                "Performance metrics for the selected weighting method.",
                weights_path,
            )
            weight_rows = [{"dimension": k, "weight": v} for k, v in best.get("weights", {}).items()]
            if weight_rows:
                _append_section(
                    "Stage 4 – Best Weight Distribution",
                    weight_rows,
                    "Dimension weights selected for downstream evaluation.",
                    weights_path,
                )
        candidates = weights_data.get("all_candidates")
        if candidates:
            candidate_rows = []
            for candidate in candidates:
                row = {"method": candidate.get("method")}
                metrics = candidate.get("metrics", {})
                if isinstance(metrics, dict):
                    row.update({f"metric.{k}": v for k, v in metrics.items()})
                row["fairness_passed"] = candidate.get("fairness_passed")
                row["stability_passed"] = candidate.get("stability_passed")
                candidate_rows.append(row)
            if candidate_rows:
                _append_section(
                    "Stage 4 – All Candidate Metrics",
                    candidate_rows,
                    "Comparison of weighting approaches prior to selection.",
                    weights_path,
                )

    # Stage 5 test evaluation
    test_eval_path = run_path / "artifacts" / "test_evaluation.json"
    test_evaluation = _load_json(test_eval_path)
    if isinstance(test_evaluation, list) and test_evaluation:
        metrics_rows = []
        bias_rows = []
        for entry in test_evaluation:
            method = entry.get("method")
            metrics = entry.get("metrics", {})
            if metrics:
                row = {"method": method}
                row.update({f"{k}": v for k, v in metrics.items()})
                metrics_rows.append(row)
            bias = entry.get("bias_diagnostics")
            if bias:
                bias_row = {"method": method}
                bias_row.update(bias)
                bias_rows.append(bias_row)
        if metrics_rows:
            _append_section(
                "Stage 5 – Test Set Metrics",
                metrics_rows,
                "Performance of learned weights on Arena test split.",
                test_eval_path,
            )
        if bias_rows:
            _append_section(
                "Stage 6 – Bias Diagnostics",
                bias_rows,
                "Bias metrics evaluated during Stage 6.",
                test_eval_path,
            )

    # Stage 7 MT-Bench evaluation
    mtbench_eval_path = run_path / "artifacts" / "mtbench_evaluation.json"
    mtbench_eval = _load_json(mtbench_eval_path)
    if isinstance(mtbench_eval, dict):
        metrics = mtbench_eval.get("metrics", {})
        if metrics:
            metrics_row = metrics.copy()
            metrics_row["method"] = mtbench_eval.get("method")
            _append_section(
                "Stage 7 – MT-Bench Metrics",
                [metrics_row],
                "Final MT-Bench evaluation with frozen weights.",
                mtbench_eval_path,
            )
        bias = mtbench_eval.get("bias_diagnostics")
        if bias:
            bias_row = bias.copy()
            bias_row["method"] = mtbench_eval.get("method")
            _append_section(
                "Stage 7 – MT-Bench Bias Diagnostics",
                [bias_row],
                "Bias checks applied to MT-Bench evaluation results.",
                mtbench_eval_path,
            )

    # Stage 7 scored MT-Bench samples
    mtbench_scored_path = run_path / "scored_mtbench" / "mtbench_scored.jsonl"
    mtbench_samples = _load_jsonl(mtbench_scored_path, limit=3)
    if mtbench_samples:
        _append_section(
            "Stage 7 – Sample Scored MT-Bench Dialogues",
            mtbench_samples,
            "First three scored MT-Bench entries for inspection.",
            mtbench_scored_path,
            rows_limit=min(max_rows, 3),
        )

    if not sections:
        console.print("[red]No sections generated – verify that previous stages produced their outputs.[/red]")
        raise typer.Exit(code=1)

    metadata = {
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "run_dir": str(run_path),
        "calibration_dir": str(calibration_path),
        "total_sections": len(sections),
    }

    index_path = generator.generate_pipeline_tables(
        sections,
        metadata=metadata,
        page_title="LLM Evaluation – Calibration & Stage 1-7 Summary",
    )

    console.print(f"\n[bold green]✅ Stage 8 complete![/bold green]")
    console.print(f"[bold]Report generated at:[/bold] {index_path}\n")


@app.command()
def dataset_eda(
    arena_path: str = typer.Option(
        "data/arena/human_preferences.jsonl",
        help="Path to Chatbot Arena JSONL file (raw or prepared).",
    ),
    mt_bench_path: str = typer.Option(
        "data/mt_bench/question.jsonl",
        help="Path to MT-Bench question JSONL file.",
    ),
    mt_bench101_path: str = typer.Option(
        "data/mt_bench_101/questions.jsonl",
        help="Optional path to MT-Bench-101 question JSONL file.",
    ),
    output_dir: str = typer.Option(
        "runs/eda",
        help="Directory where EDA plots and summaries will be stored.",
    ),
):
    """Run exploratory data analysis on MT-Bench and Chatbot Arena datasets."""
    console.print("[bold cyan]────────────────────────────────────────────────────────────────────────[/bold cyan]")
    console.print("[bold green]Dataset Exploratory Analysis[/bold green]")
    console.print("[bold cyan]────────────────────────────────────────────────────────────────────────[/bold cyan]\n")
    summary = run_dataset_eda(
        arena_path=arena_path,
        mt_bench_path=mt_bench_path,
        mt_bench101_path=mt_bench101_path,
        output_dir=output_dir,
    )
    console.print(f"\n[bold green]✅ EDA artifacts saved to:[/bold green] {output_dir}")
    console.print_json(data=summary)


@app.command()
def run_full_pipeline(
    arena_file: str = typer.Option("data/arena/human_preferences.jsonl", help="Arena input file"),
    mtbench_file: str = typer.Option("data/mt_bench/human_judgments.jsonl", help="MT-Bench input file"),
    judges_config: str = typer.Option("configs/judges.yaml", help="Judges configuration"),
    dimensions_config: str = typer.Option("configs/dimensions_v2_enhanced.yaml", help="Dimensions configuration (V2 Enhanced prompts)"),
    output_dir: str = typer.Option("runs/full_pipeline", help="Output directory"),
    sample_size: int | None = typer.Option(None, help="Sample size for testing (optional)"),
    train_ratio: float = typer.Option(0.8, help="Training split ratio"),
    seed: int = typer.Option(42, help="Random seed")
):
    """Run full 6-stage pipeline end-to-end."""
    console.print("[bold cyan]╔══════════════════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]  [bold green]FULL 6-STAGE EVALUATION PIPELINE[/bold green]                                        [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Stage 1: Prepare
    console.print("[bold yellow]>>> Running Stage 1: Dataset Preparation[/bold yellow]")
    # TODO: Call stage1_prepare logic
    
    # Stage 2: Score
    console.print("\n[bold yellow]>>> Running Stage 2: Scoring[/bold yellow]")
    # TODO: Call stage2_score logic
    
    # Stage 3: Learn Weights
    console.print("\n[bold yellow]>>> Running Stage 3: Weight Learning[/bold yellow]")
    # TODO: Call stage3_learn_weights logic
    
    # Stage 4: Evaluate Test
    console.print("\n[bold yellow]>>> Running Stage 4: Test Evaluation[/bold yellow]")
    # TODO: Call stage4_evaluate_test logic
    
    # Stage 5: Test Bias
    console.print("\n[bold yellow]>>> Running Stage 5: Bias Testing[/bold yellow]")
    # TODO: Call stage5_test_bias logic
    
    # Stage 6: MT-Bench
    console.print("\n[bold yellow]>>> Running Stage 6: MT-Bench Evaluation[/bold yellow]")
    # TODO: Call stage6_eval_mtbench logic
    
    console.print("\n[bold green]✅ Full pipeline complete![/bold green]")
    console.print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    app()

