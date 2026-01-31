"""Exploratory data analysis helpers for MT-Bench and Chatbot Arena."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

try:
    import plotly.express as px

    PLOTLY_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback path
    PLOTLY_AVAILABLE = False


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    records: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _safe_word_count(text: str | None) -> int:
    if not text:
        return 0
    return len(text.split())


def _conversation_word_count(messages: Iterable[dict[str, Any]]) -> int:
    return sum(_safe_word_count(msg.get("content")) for msg in messages)


class DatasetEDA:
    """Generate descriptive statistics and plots for key datasets."""

    def __init__(self, output_dir: Path | str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------
    def run(
        self,
        arena_path: Path | None = None,
        mt_bench_path: Path | None = None,
        mt_bench101_path: Path | None = None,
    ) -> dict[str, Any]:
        """Run EDA for the requested datasets and emit artifacts."""
        summary: dict[str, Any] = {}
        plot_paths: list[str] = []

        if arena_path:
            arena_stats, arena_plots = self._analyze_arena(arena_path)
            summary["arena"] = arena_stats
            plot_paths.extend(arena_plots)

        if mt_bench_path:
            mt_stats, mt_plots, mt_turns = self._analyze_mt_bench(
                mt_bench_path, dataset_name="mt_bench"
            )
            summary["mt_bench"] = mt_stats
            plot_paths.extend(mt_plots)
        else:
            mt_turns = pd.Series(dtype=int)

        if mt_bench101_path and mt_bench101_path.exists():
            mt101_stats, mt101_plots, mt101_turns = self._analyze_mt_bench(
                mt_bench101_path, dataset_name="mt_bench_101"
            )
            summary["mt_bench_101"] = mt101_stats
            plot_paths.extend(mt101_plots)
        else:
            mt101_turns = pd.Series(dtype=int)

        # Combined comparison plot if multiple datasets were analysed
        comparison_series = {
            "arena": summary.get("arena", {}).get("turn_count_distribution"),
            "mt_bench": mt_turns,
        }
        if "mt_bench_101" in summary:
            comparison_series["mt_bench_101"] = mt101_turns
        self._plot_turn_comparison(comparison_series)

        summary_path = self.output_dir / "eda_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        summary["artifacts"] = {
            "summary_file": str(summary_path),
            "plots": plot_paths,
        }
        return summary

    # ------------------------------------------------------------------
    # Arena analysis
    # ------------------------------------------------------------------
    def _analyze_arena(
        self, arena_path: Path
    ) -> tuple[dict[str, Any], list[str]]:
        data = _read_jsonl(arena_path)
        if not data:
            raise ValueError(f"No records found in Arena file: {arena_path}")

        processed_rows = []
        for row in data:
            conv_a = row.get("conversation_a", [])
            conv_b = row.get("conversation_b", [])
            words_a = _conversation_word_count(conv_a)
            words_b = _conversation_word_count(conv_b)
            length_a = len(conv_a)
            length_b = len(conv_b)

            processed_rows.append(
                {
                    "question_id": row.get("question_id"),
                    "model_a": row.get("model_a"),
                    "model_b": row.get("model_b"),
                    "winner": row.get("winner", "unknown"),
                    "language": row.get("language", "unknown"),
                    "turn_field": row.get("turn"),
                    "turns_a": length_a,
                    "turns_b": length_b,
                    "max_turns": max(length_a, length_b),
                    "assistant_words_a": words_a,
                    "assistant_words_b": words_b,
                    "word_gap": words_a - words_b,
                }
            )

        df = pd.DataFrame(processed_rows)
        plot_paths: list[str] = []

        summary = {
            "num_examples": int(len(df)),
            "winner_distribution": df["winner"].value_counts().to_dict(),
            "language_distribution": df["language"].value_counts().head(10).to_dict(),
            "mean_turns": float(df["max_turns"].mean()),
            "median_turns": float(df["max_turns"].median()),
            "mean_word_gap": float(df["word_gap"].mean()),
            "position_a_win_rate": float((df["winner"] == "model_a").mean()),
            "turn_count_distribution": df["max_turns"].tolist(),
        }

        plot_paths.append(
            self._plot_histogram(
                df,
                column="max_turns",
                title="Chatbot Arena Conversation Length",
                x_label="Turns per dialogue",
                output_name="arena_turn_hist.html",
            )
        )
        plot_paths.append(
            self._plot_histogram(
                df,
                column="word_gap",
                title="Assistant Word Count Gap (Model A - Model B)",
                x_label="Word difference",
                output_name="arena_word_gap_hist.html",
                nbins=40,
            )
        )
        plot_paths.append(
            self._plot_bar(
                df,
                column="winner",
                title="Winner Distribution (Arena)",
                output_name="arena_winner_bar.html",
            )
        )

        return summary, plot_paths

    # ------------------------------------------------------------------
    # MT-Bench analysis
    # ------------------------------------------------------------------
    def _analyze_mt_bench(
        self, question_path: Path, dataset_name: str
    ) -> tuple[dict[str, Any], list[str], pd.Series]:
        data = _read_jsonl(question_path)
        if not data:
            raise ValueError(f"No records found in MT-Bench file: {question_path}")

        processed_rows = []
        for row in data:
            turns = row.get("turns", [])
            processed_rows.append(
                {
                    "question_id": row.get("question_id"),
                    "category": row.get("category", "unknown"),
                    "turn_count": len(turns),
                    "prompt_word_count": sum(_safe_word_count(t) for t in turns),
                }
            )

        df = pd.DataFrame(processed_rows)
        plot_paths: list[str] = []

        summary = {
            "num_prompts": int(len(df)),
            "category_distribution": df["category"].value_counts().to_dict(),
            "mean_turns": float(df["turn_count"].mean()),
            "median_turns": float(df["turn_count"].median()),
            "mean_prompt_words": float(df["prompt_word_count"].mean()),
        }

        plot_paths.append(
            self._plot_bar(
                df,
                column="category",
                title=f"{dataset_name.upper()} Category Distribution",
                output_name=f"{dataset_name}_category_bar.html",
            )
        )
        plot_paths.append(
            self._plot_histogram(
                df,
                column="turn_count",
                title=f"{dataset_name.upper()} Turn Count",
                x_label="Turns per prompt",
                output_name=f"{dataset_name}_turn_hist.html",
            )
        )

        return summary, plot_paths, df["turn_count"]

    # ------------------------------------------------------------------
    # Plot helpers
    # ------------------------------------------------------------------
    def _plot_histogram(
        self,
        df: pd.DataFrame,
        column: str,
        title: str,
        x_label: str,
        output_name: str,
        nbins: int = 30,
    ) -> str:
        output_path = self.output_dir / output_name
        if PLOTLY_AVAILABLE:
            fig = px.histogram(df, x=column, nbins=nbins, title=title)
            fig.update_layout(xaxis_title=x_label, yaxis_title="Count")
            fig.write_html(output_path)
        else:  # pragma: no cover - fallback path
            counts = df[column].value_counts().sort_index()
            output_path = output_path.with_suffix(".txt")
            output_path.write_text(counts.to_string(), encoding="utf-8")
        return str(output_path)

    def _plot_bar(
        self,
        df: pd.DataFrame,
        column: str,
        title: str,
        output_name: str,
    ) -> str:
        output_path = self.output_dir / output_name
        if PLOTLY_AVAILABLE:
            agg = (
                df[column]
                .value_counts()
                .reset_index()
                .rename(columns={"index": column, column: "count"})
            )
            fig = px.bar(agg, x=column, y="count", title=title)
            fig.update_layout(xaxis_title=column.title(), yaxis_title="Count")
            fig.write_html(output_path)
        else:  # pragma: no cover - fallback path
            counts = df[column].value_counts()
            output_path = output_path.with_suffix(".txt")
            output_path.write_text(counts.to_string(), encoding="utf-8")
        return str(output_path)

    def _plot_turn_comparison(
        self, series_dict: dict[str, Iterable[int]] | None
    ) -> None:
        if not series_dict:
            return

        records = []
        for dataset_name, values in series_dict.items():
            if values is None:
                continue
            if isinstance(values, pd.Series):
                iterable = values.values
            else:
                iterable = list(values)
            if len(iterable) == 0:
                continue
            for value in iterable:
                records.append({"dataset": dataset_name, "turns": value})

        if not records:
            return

        output_path = self.output_dir / "turn_count_comparison.html"
        if PLOTLY_AVAILABLE:
            comp_df = pd.DataFrame.from_records(records)
            fig = px.histogram(
                comp_df,
                x="turns",
                color="dataset",
                barmode="overlay",
                title="Turn Count Comparison",
            )
            fig.update_layout(xaxis_title="Turns", yaxis_title="Count")
            fig.write_html(output_path)
        else:  # pragma: no cover - fallback path
            comp_df = pd.DataFrame.from_records(records)
            summary = comp_df.groupby("dataset")["turns"].describe()
            output_path = output_path.with_suffix(".txt")
            output_path.write_text(summary.to_string(), encoding="utf-8")


def run_dataset_eda(
    arena_path: str | None,
    mt_bench_path: str | None,
    mt_bench101_path: str | None,
    output_dir: str,
) -> dict[str, Any]:
    """Convenience wrapper for CLI integration."""
    eda = DatasetEDA(output_dir=output_dir)

    arena = Path(arena_path) if arena_path else None
    mt_bench = Path(mt_bench_path) if mt_bench_path else None
    mt_bench101 = Path(mt_bench101_path) if mt_bench101_path else None

    return eda.run(
        arena_path=arena,
        mt_bench_path=mt_bench,
        mt_bench101_path=mt_bench101,
    )


__all__ = ["DatasetEDA", "run_dataset_eda"]

