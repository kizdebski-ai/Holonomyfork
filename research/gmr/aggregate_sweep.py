#!/usr/bin/env python3
"""Join GMR structural outputs with protocol-consistent benchmark results."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import HfApi
from scipy.stats import pearsonr, rankdata, spearmanr


BENCHMARK_COLUMNS = [
    "ifeval_strict", "bbh", "math_hard", "gpqa", "mmlu_pro", "musr",
    "ollv2_mean_available",
]
GMR_FEATURES = [
    "gmr_relational_deviation_rms_mean",
    "gmr_mean_absolute_log_lambda_mean",
    "gmr_stein_loss_mean",
    "gmr_relational_surplus_mean",
    "gmr_relational_amplification_mean",
    "gmr_lambda_median_mean",
    "gmr_lambda_q05_mean",
    "gmr_lambda_q95_mean",
    "gmr_effect_to_null_noise_mean",
    "gmr_relative_gram_displacement_mean",
    "gmr_profile_slope_rms",
    "gmr_profile_range_rms",
    "gmr_peak_rms",
]


def numeric(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def model_parameters(api: HfApi, model_id: str) -> float | None:
    try:
        info = api.model_info(model_id)
        safetensors = getattr(info, "safetensors", None)
        total = getattr(safetensors, "total", None) if safetensors else None
        return float(total) if total else None
    except Exception:
        return None


def flatten_summary(summary: dict, cohort: str, slug: str, api: HfApi) -> dict[str, Any]:
    metadata = summary["metadata"]
    aggregate = summary["aggregate"]
    arch = aggregate["architecture"]
    row: dict[str, Any] = {
        "model_id": metadata["model_id"],
        "slug": slug,
        "cohort": cohort,
        "gmr_status": "success",
        "parameters": model_parameters(api, metadata["model_id"]),
        "model_type": arch["model_type"],
        "adapter": arch["adapter"],
        "hidden_size": arch["hidden_size"],
        "num_layers": arch["num_hidden_layers"],
        "num_attention_heads": arch["num_attention_heads"],
        "num_kv_heads": arch["num_key_value_heads"],
        "head_dim": arch["head_dim"],
        "gmr_total_elapsed_seconds": summary.get("total_elapsed_seconds"),
    }
    for name, stats in aggregate["metrics"].items():
        for statistic, value in stats.items():
            row[f"gmr_{name}_{statistic}"] = value

    profile = sorted(
        aggregate.get("depth_profile", {}).values(),
        key=lambda item: item["relative_depth"],
    )
    if profile:
        x = np.asarray([item["relative_depth"] for item in profile], dtype=float)
        y = np.asarray([item["relational_deviation_rms_mean"] for item in profile], dtype=float)
        row["gmr_early_rms"] = float(y[0])
        row["gmr_middle_rms"] = float(y[len(y) // 2])
        row["gmr_late_rms"] = float(y[-1])
        row["gmr_peak_rms"] = float(y.max())
        row["gmr_peak_relative_depth"] = float(x[int(y.argmax())])
        row["gmr_profile_range_rms"] = float(y.max() - y.min())
        row["gmr_profile_slope_rms"] = (
            float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else 0.0
        )
    return row


def residualize(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(values)), controls])
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    return values - design @ beta


def correlation_rows(frame: pd.DataFrame, scope: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for feature in GMR_FEATURES:
        if feature not in frame:
            continue
        for benchmark in BENCHMARK_COLUMNS:
            if benchmark not in frame:
                continue
            columns = [feature, benchmark, "parameters"]
            subset = frame[columns].dropna()
            if len(subset) < 4:
                continue
            x = subset[feature].to_numpy(float)
            y = subset[benchmark].to_numpy(float)
            params = subset["parameters"].to_numpy(float)
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            pearson = pearsonr(x, y)
            spearman = spearmanr(x, y)
            log_params = np.log(params)
            rx = residualize(x, log_params[:, None])
            ry = residualize(y, log_params[:, None])
            partial_pearson = pearsonr(rx, ry) if np.std(rx) and np.std(ry) else None
            rank_x, rank_y, rank_p = rankdata(x), rankdata(y), rankdata(log_params)
            rrx = residualize(rank_x, rank_p[:, None])
            rry = residualize(rank_y, rank_p[:, None])
            partial_spearman = pearsonr(rrx, rry) if np.std(rrx) and np.std(rry) else None
            output.append({
                "scope": scope,
                "n": len(subset),
                "gmr_feature": feature,
                "benchmark": benchmark,
                "pearson_r": float(pearson.statistic),
                "pearson_p": float(pearson.pvalue),
                "spearman_rho": float(spearman.statistic),
                "spearman_p": float(spearman.pvalue),
                "partial_pearson_log_params": (
                    float(partial_pearson.statistic) if partial_pearson else None
                ),
                "partial_pearson_p": (
                    float(partial_pearson.pvalue) if partial_pearson else None
                ),
                "partial_spearman_log_params": (
                    float(partial_spearman.statistic) if partial_spearman else None
                ),
                "partial_spearman_p": (
                    float(partial_spearman.pvalue) if partial_spearman else None
                ),
            })
    return output


def add_bh_qvalues(rows: list[dict[str, Any]], key: str, output_key: str) -> None:
    indexed = [(index, row[key]) for index, row in enumerate(rows) if row.get(key) is not None]
    indexed.sort(key=lambda item: item[1])
    m = len(indexed)
    qvalues = [1.0] * m
    running = 1.0
    for reverse_index in range(m - 1, -1, -1):
        _, p = indexed[reverse_index]
        rank = reverse_index + 1
        running = min(running, float(p) * m / rank)
        qvalues[reverse_index] = running
    for (pair, qvalue) in zip(indexed, qvalues):
        rows[pair[0]][output_key] = qvalue


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--models-json", type=Path, required=True)
    parser.add_argument("--benchmarks-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.models_json.read_text())
    by_slug = {item["slug"]: item for item in manifest}
    api = HfApi()

    rows: list[dict[str, Any]] = []
    summaries = list(args.results_root.rglob("summary.json"))
    for path in summaries:
        try:
            summary = json.loads(path.read_text())
            model_id = summary["metadata"]["model_id"]
        except Exception:
            continue
        item = next((entry for entry in manifest if entry["model_id"] == model_id), None)
        if item is None:
            continue
        rows.append(flatten_summary(summary, item["cohort"], item["slug"], api))

    found = {row["model_id"] for row in rows}
    for item in manifest:
        if item["model_id"] not in found:
            rows.append({
                "model_id": item["model_id"],
                "slug": item["slug"],
                "cohort": item["cohort"],
                "gmr_status": "missing_or_failed",
                "parameters": model_parameters(api, item["model_id"]),
            })

    gmr = pd.DataFrame(rows)
    benchmarks = pd.read_csv(args.benchmarks_csv)
    joined = gmr.merge(benchmarks, on=["model_id", "slug", "cohort"], how="left")
    joined["log10_parameters"] = np.log10(joined["parameters"])

    core = joined[
        (joined["cohort"] == "benchmark_core")
        & (joined["gmr_status"] == "success")
        & (joined["benchmark_status"] == "complete")
    ].copy()
    common_tasks = [column for column in BENCHMARK_COLUMNS[:-1] if core[column].notna().all()]
    if common_tasks:
        core["ollv2_common_mean"] = core[common_tasks].mean(axis=1)
        joined = joined.merge(
            core[["model_id", "ollv2_common_mean"]], on="model_id", how="left"
        )
        if "ollv2_common_mean" not in BENCHMARK_COLUMNS:
            BENCHMARK_COLUMNS.append("ollv2_common_mean")

    correlations = correlation_rows(core, "benchmark_core_all_architectures")
    qwen25 = core[core["model_id"].str.startswith("Qwen/Qwen2.5-")]
    correlations += correlation_rows(qwen25, "qwen2.5_size_series")
    add_bh_qvalues(correlations, "spearman_p", "spearman_q_bh")
    add_bh_qvalues(correlations, "partial_spearman_p", "partial_spearman_q_bh")
    corr = pd.DataFrame(correlations)

    gmr.to_csv(args.output_dir / "gmr_model_summary.csv", index=False)
    joined.to_csv(args.output_dir / "gmr_benchmarks_joined.csv", index=False)
    corr.to_csv(args.output_dir / "gmr_correlations.csv", index=False)

    strongest = []
    if not corr.empty:
        ranked = corr.assign(abs_partial=corr["partial_spearman_log_params"].abs())
        strongest = ranked.sort_values("abs_partial", ascending=False).head(25).drop(
            columns=["abs_partial"]
        ).to_dict(orient="records")
    report = {
        "models_requested": len(manifest),
        "gmr_success": int((gmr["gmr_status"] == "success").sum()),
        "benchmark_core_complete": len(core),
        "common_ollv2_tasks": common_tasks,
        "correlation_warning": (
            "Exploratory small-N correlations; size, architecture, training data and post-training remain confounded. "
            "BH q-values are reported, but findings require replication and interventions."
        ),
        "strongest_partial_spearman_associations": strongest,
    }
    (args.output_dir / "analysis_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
