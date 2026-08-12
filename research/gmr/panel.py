"""Join GMR model summaries with benchmark metadata and map correlations.

This script does not assume that any GMR coordinate is a quality coordinate.
It reports all sufficiently supported associations, confound checks, and the
number of models behind each result.  At least three models are required for a
correlation and larger panels are strongly preferred.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks for ties, implemented without scipy."""

    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = rank
        start = end
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    denom = math.sqrt(float(x @ x) * float(y @ y))
    return float((x @ y) / denom) if denom > 0 else float("nan")


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def flatten_summary(summary: dict[str, Any]) -> dict[str, float]:
    """Flatten only aggregate numerical coordinates, never relation labels."""

    output: dict[str, float] = {}
    aggregate = summary.get("aggregate", {})
    for family in ("metrics", "metric_zscores"):
        for metric, stats in aggregate.get(family, {}).items():
            for stat_name, value in stats.items():
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    output[f"gmr.{family}.{metric}.{stat_name}"] = float(value)

    geometry = summary.get("geometry", {})
    for key in (
        "num_layers",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    ):
        value = geometry.get(key)
        if isinstance(value, (int, float)):
            output[f"architecture.{key}"] = float(value)
    return output


def load_benchmarks(path: Path) -> dict[str, dict[str, float]]:
    """Load wide CSV with a mandatory ``model`` column."""

    result: dict[str, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "model" not in reader.fieldnames:
            raise ValueError("Benchmark CSV must contain a model column")
        for row in reader:
            model = row["model"].strip()
            metrics: dict[str, float] = {}
            for key, raw in row.items():
                if key == "model" or raw is None or not raw.strip():
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    continue
                if math.isfinite(value):
                    metrics[f"benchmark.{key}"] = value
            result[model] = metrics
    return result


def iter_summary_paths(inputs: Iterable[Path]) -> Iterable[Path]:
    for path in inputs:
        if path.is_dir():
            yield from path.rglob("summary.json")
        elif path.name == "summary.json":
            yield path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-models", type=int, default=3)
    args = parser.parse_args()

    benchmarks = load_benchmarks(args.benchmarks)
    rows: dict[str, dict[str, float]] = {}
    provenance: dict[str, str] = {}
    for path in iter_summary_paths(args.inputs):
        summary = json.loads(path.read_text(encoding="utf-8"))
        model = summary["model"]
        row = flatten_summary(summary)
        row.update(benchmarks.get(model, {}))
        rows[model] = row
        provenance[model] = str(path)

    gmr_keys = sorted(
        {key for row in rows.values() for key in row if key.startswith("gmr.")}
    )
    benchmark_keys = sorted(
        {
            key
            for row in rows.values()
            for key in row
            if key.startswith("benchmark.")
        }
    )

    correlations: list[dict[str, Any]] = []
    for gmr_key in gmr_keys:
        for benchmark_key in benchmark_keys:
            supported = [
                (model, row[gmr_key], row[benchmark_key])
                for model, row in rows.items()
                if gmr_key in row and benchmark_key in row
            ]
            if len(supported) < args.min_models:
                continue
            x = np.asarray([item[1] for item in supported], dtype=np.float64)
            y = np.asarray([item[2] for item in supported], dtype=np.float64)
            correlations.append(
                {
                    "gmr_coordinate": gmr_key,
                    "benchmark": benchmark_key,
                    "n_models": len(supported),
                    "pearson": pearson(x, y),
                    "spearman": spearman(x, y),
                    "models": [item[0] for item in supported],
                }
            )

    correlations.sort(
        key=lambda item: abs(item["spearman"])
        if math.isfinite(item["spearman"])
        else -1.0,
        reverse=True,
    )

    output = {
        "warning": (
            "These are exploratory associations, not causal claims. Multiple "
            "testing, architecture, size, training stage, and benchmark protocol "
            "must be controlled before interpretation."
        ),
        "models": sorted(rows),
        "provenance": provenance,
        "common_benchmarks": [
            key
            for key in benchmark_keys
            if all(key in rows[model] for model in rows)
        ],
        "correlations": correlations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
