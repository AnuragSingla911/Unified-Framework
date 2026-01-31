"""Configuration loading and validation."""

from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel, Field


class DatasetConfig(BaseModel):
    """Configuration for a dataset."""
    name: str
    path: str
    role: str  # calibration, augmentation, benchmark
    adapter: str
    params: dict[str, Any] = Field(default_factory=dict)


class JudgeConfig(BaseModel):
    """Configuration for a judge."""
    judge_id: str
    type: str  # openai, anthropic, local
    model: str
    temperature: float = 0.0
    max_retries: int = 3


class DimensionConfig(BaseModel):
    """Configuration for an evaluation dimension."""
    name: str
    description: str
    criteria: str
    scale: dict[int, str]
    few_shot_examples: list[dict[str, Any]] = Field(default_factory=list)


class CalibrationConfig(BaseModel):
    """Configuration for judge calibration."""
    calibration: dict[str, Any] = Field(default_factory=dict)


class RunConfig(BaseModel):
    """Configuration for an evaluation run."""
    seed: int = 42
    stages: list[str] = Field(
        default_factory=lambda: [
            "load", "preprocess", "judge", "normalize", 
            "bias", "aggregate", "rank", "bootstrap", "report"
        ]
    )
    dataset_roles: dict[str, list[str]] = Field(
        default_factory=lambda: {"include": ["benchmark"]}
    )
    sample_size: int | None = None  # Optional: limit dialogues for quick testing
    judging: dict[str, Any] = Field(default_factory=dict)
    aggregation: dict[str, Any] = Field(default_factory=dict)
    bootstrap: dict[str, Any] = Field(default_factory=dict)
    report: dict[str, Any] = Field(default_factory=dict)


class ConfigLoader:
    """Load and validate configuration files."""
    
    def __init__(self, config_dir: Path | str = "configs"):
        """Initialize config loader.
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = Path(config_dir)
    
    def load_datasets(self) -> list[DatasetConfig]:
        """Load dataset configurations."""
        datasets_file = self.config_dir / "datasets.yaml"
        
        if not datasets_file.exists():
            return []
        
        with open(datasets_file, 'r') as f:
            data = yaml.safe_load(f)
        
        datasets = []
        for ds_dict in data.get("datasets", []):
            datasets.append(DatasetConfig(**ds_dict))
        
        return datasets
    
    def load_judges(self, config_file: str | None = None) -> list[JudgeConfig]:
        """Load judge configurations.
        
        Args:
            config_file: Optional path to judges config file (relative to config_dir or absolute)
        """
        if config_file:
            judges_file = Path(config_file)
            
            # If absolute path, use as-is
            if judges_file.is_absolute():
                pass
            # If path starts with config_dir name, use from workspace root
            elif str(config_file).startswith(str(self.config_dir) + "/"):
                judges_file = Path(config_file)
            # Otherwise, relative to config_dir
            else:
                judges_file = self.config_dir / config_file
        else:
            judges_file = self.config_dir / "judges.yaml"
        
        if not judges_file.exists():
            return self._default_judges()
        
        with open(judges_file, 'r') as f:
            data = yaml.safe_load(f)
        
        judges = []
        for judge_dict in data.get("judges", []):
            judges.append(JudgeConfig(**judge_dict))
        
        return judges
    
    def load_dimensions(self, config_file: str | None = None) -> list[DimensionConfig]:
        """Load dimension configurations.
        
        Args:
            config_file: Optional path to dimensions config file (relative to config_dir or absolute)
        """
        if config_file:
            dim_file = Path(config_file)
            
            # If absolute path, use as-is
            if dim_file.is_absolute():
                pass
            # If path starts with config_dir name, use from workspace root
            elif str(config_file).startswith(str(self.config_dir) + "/"):
                dim_file = Path(config_file)
            # Otherwise, relative to config_dir
            else:
                dim_file = self.config_dir / config_file
        else:
            dim_file = self.config_dir / "dimensions.yaml"
        
        if not dim_file.exists():
            return self._default_dimensions()
        
        with open(dim_file, 'r') as f:
            data = yaml.safe_load(f)
        
        dimensions = []
        for dim_dict in data.get("dimensions", []):
            dimensions.append(DimensionConfig(**dim_dict))
        
        return dimensions
    
    def load_run_config(self, config_path: Path | str | None = None) -> RunConfig:
        """Load run configuration."""
        if config_path:
            run_file = Path(config_path)
        else:
            run_file = self.config_dir / "run.yaml"
        
        if not run_file.exists():
            return RunConfig()
        
        with open(run_file, 'r') as f:
            data = yaml.safe_load(f)
        
        # Handle ${timestamp} in paths
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        def replace_timestamp(obj: Any) -> Any:
            if isinstance(obj, str):
                return obj.replace("${timestamp}", timestamp)
            elif isinstance(obj, dict):
                return {k: replace_timestamp(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [replace_timestamp(item) for item in obj]
            return obj
        
        data = replace_timestamp(data)
        
        pipeline_data = data.get("pipeline", {})
        return RunConfig(**pipeline_data)
    
    def load_calibration_config(self, config_path: Path | str | None = None) -> CalibrationConfig:
        """Load calibration configuration.
        
        Args:
            config_path: Optional path to calibration config file
        """
        if config_path:
            calib_file = Path(config_path)
        else:
            calib_file = self.config_dir / "calibration.yaml"
        
        if not calib_file.exists():
            return CalibrationConfig()
        
        with open(calib_file, 'r') as f:
            data = yaml.safe_load(f)
        
        # Handle ${timestamp} in paths
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        def replace_timestamp(obj: Any) -> Any:
            if isinstance(obj, str):
                return obj.replace("${timestamp}", timestamp)
            elif isinstance(obj, dict):
                return {k: replace_timestamp(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [replace_timestamp(item) for item in obj]
            return obj
        
        data = replace_timestamp(data)
        
        return CalibrationConfig(**data)
    
    def _default_judges(self) -> list[JudgeConfig]:
        """Default judge configurations."""
        return [
            JudgeConfig(
                judge_id="gpt-4o-mini",
                type="openai",
                model="gpt-4o-mini"
            ),
            JudgeConfig(
                judge_id="claude-3.5-sonnet",
                type="anthropic",
                model="claude-3-5-sonnet-20241022"
            )
        ]
    
    def _default_dimensions(self) -> list[DimensionConfig]:
        """Default dimension configurations."""
        return [
            DimensionConfig(
                name="relevance",
                description="How relevant and on-topic are the responses",
                criteria="Evaluate whether responses directly address user queries",
                scale={1: "Off-topic", 3: "Partially relevant", 5: "Highly relevant"}
            ),
            DimensionConfig(
                name="coherence",
                description="Logical flow and consistency across turns",
                criteria="Assess multi-turn coherence and context maintenance",
                scale={1: "Incoherent", 3: "Mostly coherent", 5: "Perfectly coherent"}
            ),
            DimensionConfig(
                name="factuality",
                description="Factual accuracy of information provided",
                criteria="Check for factual errors and hallucinations",
                scale={1: "Many errors", 3: "Mostly accurate", 5: "Fully accurate"}
            ),
            DimensionConfig(
                name="helpfulness",
                description="Overall helpfulness to the user",
                criteria="Evaluate practical value and completeness",
                scale={1: "Not helpful", 3: "Somewhat helpful", 5: "Very helpful"}
            )
        ]

