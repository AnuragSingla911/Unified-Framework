"""Dashboard and visualization generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


class DashboardGenerator:
    """Generate HTML dashboards for evaluation results."""
    
    def __init__(self, output_dir: Path | str):
        """Initialize dashboard generator.
        
        Args:
            output_dir: Directory to save dashboard files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Tabular dashboard generation
    # ------------------------------------------------------------------
    def generate_pipeline_tables(
        self,
        sections: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
        page_title: str = "LLM Evaluation Pipeline Report"
    ) -> Path:
        """Generate dashboard composed of HTML tables.

        Args:
            sections: List of table descriptors with keys:
                - title (str): Section title
                - data (Any): JSON-serialisable data (dict/list/etc.)
                - description (str, optional): Section description
                - source (str, optional): Underlying file path
                - max_rows (int, optional): Max rows to show (default 200)
            metadata: Optional dict with additional info to display on top.
            page_title: Page title for HTML

        Returns:
            Path to generated index.html
        """
        html_sections: list[str] = []

        for section in sections:
            title = section.get("title", "Untitled Section")
            data = section.get("data", {})
            description = section.get("description")
            source = section.get("source")
            max_rows = section.get("max_rows", 200)

            table_html, truncated, total_rows = self._to_table_html(data, max_rows=max_rows)

            meta_info = ""
            if source:
                meta_info += f'<p class="meta">Source: <code>{source}</code></p>'
            if truncated:
                meta_info += (
                    f'<p class="meta warning">Showing first {max_rows} of {total_rows} rows.</p>'
                )

            desc_html = f"<p>{description}</p>" if description else ""

            html_sections.append(
                f"""
                <section class="card">
                    <h2>{title}</h2>
                    {desc_html}
                    {meta_info}
                    <div class="table-wrapper">
                        {table_html}
                    </div>
                </section>
                """
            )

        meta_block = ""
        if metadata:
            meta_rows = []
            for key, value in metadata.items():
                if isinstance(value, (dict, list)):
                    value_repr = json.dumps(value, indent=2, ensure_ascii=False)
                else:
                    value_repr = value
                meta_rows.append({"Field": key, "Value": value_repr})

            meta_table, _, _ = self._to_table_html(meta_rows, max_rows=len(meta_rows) or 1)
            meta_block = f"""
            <section class="card">
                <h2>Run Metadata</h2>
                <div class="table-wrapper">
                    {meta_table}
                </div>
            </section>
            """

        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>{page_title}</title>
    <style>
        :root {{
            color-scheme: light dark;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 24px;
            background-color: #f5f5f5;
            color: #1f2933;
        }}
        .header {{
            background: linear-gradient(135deg, #1f77b4, #3a7bd5);
            color: white;
            padding: 24px;
            border-radius: 12px;
            margin-bottom: 24px;
            box-shadow: 0 10px 25px rgba(31, 119, 180, 0.25);
        }}
        .header h1 {{
            margin: 0 0 8px 0;
        }}
        .header p {{
            margin: 0;
            opacity: 0.9;
        }}
        section.card {{
            background: white;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
        }}
        section.card h2 {{
            margin-top: 0;
            color: #0f172a;
        }}
        section.card p {{
            color: #475569;
        }}
        .meta {{
            font-size: 0.85rem;
            color: #475569;
            margin: 8px 0 0 0;
        }}
        .meta.warning {{
            color: #b45309;
        }}
        .table-wrapper {{
            overflow-x: auto;
        }}
        table.data-table {{
            border-collapse: collapse;
            width: 100%;
            margin-top: 12px;
        }}
        table.data-table th,
        table.data-table td {{
            border: 1px solid rgba(148, 163, 184, 0.5);
            padding: 8px 12px;
            text-align: left;
            vertical-align: top;
            background-color: white;
        }}
        table.data-table th {{
            background-color: rgba(15, 23, 42, 0.08);
            font-weight: 600;
            color: #0f172a;
        }}
        code {{
            background-color: rgba(15, 23, 42, 0.08);
            padding: 2px 6px;
            border-radius: 4px;
            font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
        }}
        @media (prefers-color-scheme: dark) {{
            body {{
                background-color: #0f172a;
                color: #e2e8f0;
            }}
            section.card {{
                background: #111c2d;
                box-shadow: 0 4px 20px rgba(15, 23, 42, 0.4);
            }}
            table.data-table th,
            table.data-table td {{
                background-color: #0b1220;
                border-color: #1e293b;
                color: #e2e8f0;
            }}
            table.data-table th {{
                background-color: #1e293b;
            }}
            code {{
                background-color: rgba(148, 163, 184, 0.2);
            }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{page_title}</h1>
        <p>Automated summary of calibration and Stage 1-7 evaluation artifacts.</p>
    </div>
    {meta_block}
    {''.join(html_sections)}
</body>
</html>
"""

        index_path = self.output_dir / "index.html"
        index_path.write_text(html_content, encoding="utf-8")
        return index_path
    
    def generate_full_dashboard(
        self,
        calibration_data: dict[str, Any],
        dimension_scores: dict[str, dict[str, float]],
        rankings: list[Any],
        correlation_data: dict[str, Any]
    ) -> Path:
        """Generate complete evaluation dashboard.
        
        Args:
            calibration_data: Judge calibration metrics
            dimension_scores: Dimension scores per model
            rankings: Ranking results
            correlation_data: Correlation with human judgments
            
        Returns:
            Path to generated index.html
        """
        if not PLOTLY_AVAILABLE:
            return self._generate_static_dashboard(
                calibration_data, dimension_scores, rankings, correlation_data
            )
        
        # Create individual plots
        calibration_fig = self._create_calibration_plot(calibration_data)
        heatmap_fig = self._create_dimension_heatmap(dimension_scores)
        ranking_fig = self._create_ranking_plot(rankings)
        correlation_fig = self._create_correlation_plot(correlation_data)
        
        # Save plots
        calibration_fig.write_html(self.output_dir / "calibration.html")
        heatmap_fig.write_html(self.output_dir / "heatmap.html")
        ranking_fig.write_html(self.output_dir / "rankings.html")
        correlation_fig.write_html(self.output_dir / "correlation.html")
        
        # Generate index page
        index_path = self._generate_index_page()
        
        return index_path
    
    def _create_calibration_plot(self, calibration_data: dict[str, Any]) -> Any:
        """Create calibration curve visualization."""
        if not PLOTLY_AVAILABLE:
            return None
        
        bins = calibration_data.get("bins", [])
        
        if not bins:
            # Empty plot
            fig = go.Figure()
            fig.add_annotation(text="No calibration data available", 
                             xref="paper", yref="paper", x=0.5, y=0.5)
            return fig
        
        # Extract data
        bin_centers = [b["bin_center"] for b in bins]
        predictions = [b["mean_prediction"] for b in bins]
        references = [b["mean_reference"] for b in bins]
        
        # Create plot
        fig = go.Figure()
        
        # Perfect calibration line
        fig.add_trace(go.Scatter(
            x=[1, 5],
            y=[1, 5],
            mode='lines',
            name='Perfect Calibration',
            line=dict(dash='dash', color='gray')
        ))
        
        # Actual calibration
        fig.add_trace(go.Scatter(
            x=predictions,
            y=references,
            mode='markers+lines',
            name='Judge Calibration',
            marker=dict(size=10)
        ))
        
        fig.update_layout(
            title="Judge Calibration Curve",
            xaxis_title="Predicted Score",
            yaxis_title="Reference Score",
            hovermode='closest'
        )
        
        return fig
    
    def _create_dimension_heatmap(self, dimension_scores: dict[str, dict[str, float]]) -> Any:
        """Create heatmap of dimension scores."""
        if not PLOTLY_AVAILABLE:
            return None
        
        # Extract models and dimensions
        models = list(dimension_scores.keys())
        if not models:
            fig = go.Figure()
            fig.add_annotation(text="No scores available", 
                             xref="paper", yref="paper", x=0.5, y=0.5)
            return fig
        
        dimensions = list(dimension_scores[models[0]].keys())
        
        # Build matrix
        matrix = []
        for model in models:
            row = [dimension_scores[model].get(dim, 0) for dim in dimensions]
            matrix.append(row)
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=matrix,
            x=dimensions,
            y=models,
            colorscale='RdYlGn',
            zmid=3,
            zmin=1,
            zmax=5,
            text=[[f"{val:.2f}" for val in row] for row in matrix],
            texttemplate="%{text}",
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title="Dimension Scores Heatmap",
            xaxis_title="Dimension",
            yaxis_title="Model",
            height=max(400, len(models) * 40)
        )
        
        return fig
    
    def _create_ranking_plot(self, rankings: list[Any]) -> Any:
        """Create ranking visualization."""
        if not PLOTLY_AVAILABLE or not rankings:
            fig = go.Figure()
            if PLOTLY_AVAILABLE:
                fig.add_annotation(text="No ranking data available", 
                                 xref="paper", yref="paper", x=0.5, y=0.5)
            return fig
        
        # Extract data
        models = []
        scores = []
        
        for ranking in rankings:
            if hasattr(ranking, 'model_id'):
                models.append(ranking.model_id)
                if hasattr(ranking, 'composite_score'):
                    scores.append(ranking.composite_score)
                elif hasattr(ranking, 'skill_estimate'):
                    scores.append(ranking.skill_estimate)
        
        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(x=models, y=scores, marker_color='steelblue')
        ])
        
        fig.update_layout(
            title="Model Rankings",
            xaxis_title="Model",
            yaxis_title="Score",
            xaxis_tickangle=-45
        )
        
        return fig
    
    def _create_correlation_plot(self, correlation_data: dict[str, Any]) -> Any:
        """Create correlation visualization."""
        if not PLOTLY_AVAILABLE:
            return None
        
        # Create summary table
        metrics = ["pearson", "spearman", "kendall"]
        values = [correlation_data.get(m, 0.0) for m in metrics]
        
        fig = go.Figure(data=[
            go.Bar(
                x=metrics,
                y=values,
                marker_color=['#1f77b4', '#ff7f0e', '#2ca02c'],
                text=[f"{v:.3f}" for v in values],
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title="Correlation with Human Judgments",
            xaxis_title="Metric",
            yaxis_title="Correlation",
            yaxis_range=[0, 1]
        )
        
        return fig
    
    def _generate_index_page(self) -> Path:
        """Generate HTML index page with embedded plots."""
        html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>LLM Evaluation Dashboard</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .header {
            background-color: #2c3e50;
            color: white;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
        }
        .plot-container {
            background-color: white;
            padding: 20px;
            margin-bottom: 20px;
            border-radius: 5px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        h1 { margin: 0; }
        h2 { color: #2c3e50; }
        iframe {
            width: 100%;
            height: 600px;
            border: none;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🤖 Unified Multi-Turn LLM Evaluation Framework</h1>
        <p>Comprehensive evaluation dashboard with calibration, scoring, and analysis</p>
    </div>
    
    <div class="plot-container">
        <h2>📊 Judge Calibration</h2>
        <iframe src="calibration.html"></iframe>
    </div>
    
    <div class="plot-container">
        <h2>🔥 Dimension Scores Heatmap</h2>
        <iframe src="heatmap.html"></iframe>
    </div>
    
    <div class="plot-container">
        <h2>🏆 Model Rankings</h2>
        <iframe src="rankings.html"></iframe>
    </div>
    
    <div class="plot-container">
        <h2>🎯 Correlation with Human Judgments</h2>
        <iframe src="correlation.html"></iframe>
    </div>
</body>
</html>
"""
        
        index_path = self.output_dir / "index.html"
        index_path.write_text(html_content)
        
        return index_path
    
    def _generate_static_dashboard(
        self,
        calibration_data: dict[str, Any],
        dimension_scores: dict[str, dict[str, float]],
        rankings: list[Any],
        correlation_data: dict[str, Any]
    ) -> Path:
        """Generate static JSON dashboard when plotly not available."""
        dashboard_data = {
            "calibration": calibration_data,
            "dimension_scores": dimension_scores,
            "rankings": [
                {
                    "model_id": getattr(r, 'model_id', 'unknown'),
                    "score": getattr(r, 'composite_score', getattr(r, 'skill_estimate', 0)),
                    "rank": getattr(r, 'rank', 0)
                }
                for r in rankings
            ],
            "correlation": correlation_data
        }
        
        # Save as JSON
        json_path = self.output_dir / "dashboard_data.json"
        with open(json_path, 'w') as f:
            json.dump(dashboard_data, f, indent=2)
        
        # Create simple HTML
        html_path = self.output_dir / "index.html"
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>LLM Evaluation Results</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        pre {{ background: #f4f4f4; padding: 10px; border-radius: 5px; }}
    </style>
</head>
<body>
    <h1>LLM Evaluation Results</h1>
    <p>Full data available in <a href="dashboard_data.json">dashboard_data.json</a></p>
    <pre>{json.dumps(dashboard_data, indent=2)}</pre>
</body>
</html>
"""
        html_path.write_text(html_content)
        
        return html_path

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _to_table_html(self, data: Any, max_rows: int = 200) -> tuple[str, bool, int]:
        """Convert JSON-like data to HTML table.

        Returns:
            tuple(html_string, truncated_flag, total_rows)
        """
        truncated = False

        if isinstance(data, pd.DataFrame):
            df = data.copy()
        elif isinstance(data, list):
            if not data:
                df = pd.DataFrame(columns=["Value"])
            elif all(isinstance(item, dict) for item in data):
                df = pd.json_normalize(data, sep=".")
            else:
                df = pd.DataFrame({"Value": data})
        elif isinstance(data, dict):
            rows = []
            for key, value in data.items():
                if isinstance(value, (dict, list)):
                    value_repr = json.dumps(value, ensure_ascii=False)
                else:
                    value_repr = value
                rows.append({"Key": key, "Value": value_repr})
            df = pd.DataFrame(rows)
        else:
            df = pd.DataFrame([{"Value": data}])

        total_rows = len(df)
        if max_rows and total_rows > max_rows:
            df = df.head(max_rows)
            truncated = True

        table_html = df.to_html(index=False, classes="data-table", escape=False)
        return table_html, truncated, total_rows

