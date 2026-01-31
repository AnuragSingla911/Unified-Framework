"""Run registry for tracking evaluation runs."""

import json
from pathlib import Path
from datetime import datetime
from typing import Any


class RunRegistry:
    """Track and manage evaluation runs."""
    
    def __init__(self, runs_dir: Path | str = "runs"):
        """Initialize run registry.
        
        Args:
            runs_dir: Directory to store run data
        """
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.registry_file = self.runs_dir / "registry.json"
    
    def create_run(self, config: dict[str, Any]) -> str:
        """Create a new run.
        
        Args:
            config: Run configuration
            
        Returns:
            Run ID (timestamp-based)
        """
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        config_file = run_dir / "config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        # Register run
        self._register_run(run_id, config)
        
        return run_id
    
    def get_run_dir(self, run_id: str) -> Path:
        """Get directory for a run.
        
        Args:
            run_id: Run identifier
            
        Returns:
            Path to run directory
        """
        return self.runs_dir / run_id
    
    def save_results(
        self,
        run_id: str,
        results: dict[str, Any],
        filename: str = "results.json"
    ) -> Path:
        """Save results for a run.
        
        Args:
            run_id: Run identifier
            results: Results dictionary
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        run_dir = self.get_run_dir(run_id)
        output_file = run_dir / filename
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        return output_file
    
    def load_results(
        self,
        run_id: str,
        filename: str = "results.json"
    ) -> dict[str, Any]:
        """Load results from a run.
        
        Args:
            run_id: Run identifier
            filename: Results filename
            
        Returns:
            Results dictionary
        """
        run_dir = self.get_run_dir(run_id)
        results_file = run_dir / filename
        
        with open(results_file, 'r') as f:
            return json.load(f)
    
    def list_runs(self) -> list[dict[str, Any]]:
        """List all registered runs.
        
        Returns:
            List of run metadata
        """
        if not self.registry_file.exists():
            return []
        
        with open(self.registry_file, 'r') as f:
            registry = json.load(f)
        
        return registry.get("runs", [])
    
    def _register_run(self, run_id: str, config: dict[str, Any]) -> None:
        """Add run to registry."""
        if self.registry_file.exists():
            with open(self.registry_file, 'r') as f:
                registry = json.load(f)
        else:
            registry = {"runs": []}
        
        registry["runs"].append({
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "config": config
        })
        
        with open(self.registry_file, 'w') as f:
            json.dump(registry, f, indent=2)

