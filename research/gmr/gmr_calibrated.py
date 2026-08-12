#!/usr/bin/env python3
"""Dimension- and architecture-calibrated GMR-v0.3 survey.

For every model/window the script builds:
- a real typed OV path moment matrix;
- an independent reference orbit-null ensemble R;
- an independent calibration orbit-null ensemble.

Each calibration null is treated as a pseudo-real model and compared with the
same R. Real spectral statistics are then expressed as z-scores and empirical
percentiles within the model's own architecture-matched null distribution.
This is intended to remove trivial width, head-count, path-count and finite-
dimensional concentration effects before cross-model comparison.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download

import gmr_pilot as gmr
import gmr_cross_model as cross
from gmr_robust import gqa_factor_randomize


def matrix_for_null(
    left: gmr.Factors,
    right: gmr.Factors,
    architecture: gmr.Architecture,
    probe: torch.Tensor,
    seed: int,
    reflections: int,
) -> np.ndarray:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    nl = gqa_factor_randomize(left, architecture, generator, reflections)
    nr = gqa_factor_randomize(right, architecture, generator, reflections)
    matrix = gmr.moment(
        gmr.path_features(nl, nr, probe), architecture.hidden_size
    )
    del nl, nr
    return matrix


def spectral_statistics(eigenvalues: np.ndarray) -> dict[str, float]:
    values = np.clip(eigenvalues, 1e-12, None)
    logs = np.log(values)
    return {
        "spectral_rms": float(np.sqrt(np.mean(logs**2))),
        "low_tail_strength": float(-np.log(np.quantile(values, 0.05))),
        "high_tail_strength": float(np.log(np.quantile(values, 0.95))),
        "median_log_shift": float(np.log(np.median(values))),
        "log_spectrum_std": float(logs.std()),
    }


def calibrate(real: float, null_values: list[float]) -> dict[str, float]:
    x = np.asarray(null_values, dtype=float)
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    median = float(np.median(x))
    mad = float(np.median(np.abs(x - median)))
    robust_scale = 1.4826 * mad
    z = (real - mean) / std if std > 1e-12 else float("nan")
    robust_z = (
        (real - median) / robust_scale if robust_scale > 1e-12 else float("nan")
    )
    # One-sided percentile: larger statistic = more departure from the null.
    percentile = (1.0 + float(np.sum(x <= real))) / (len(x) + 1.0)
    upper_p = (1.0 + float(np.sum(x >= real))) / (len(x) + 1.0)
    return {
        "real": float(real),
        "null_mean": mean,
        "null_std": std,
        "null_median": median,
        "null_mad": mad,
        "z": float(z),
        "robust_z": float(robust_z),
        "empirical_percentile": float(percentile),
        "empirical_upper_p": float(upper_p),
    }


def depth_profile(rows: list[dict[str, Any]], statistic: str) -> dict[str, float]:
    ordered = sorted(rows, key=lambda row: row["normalized_depth"])
    x = np.asarray([row["normalized_depth"] for row in ordered], dtype=float)
    z = np.asarray([row[f"{statistic}_z"] for row in ordered], dtype=float)
    rz = np.asarray([row[f"{statistic}_robust_z"] for row in ordered], dtype=float)
    finite = np.isfinite(z)
    finite_r = np.isfinite(rz)
    if finite.sum() > 1:
        auc = float(np.trapezoid(z[finite], x[finite]))
    elif finite.sum() == 1:
        auc = float(z[finite][0])
    else:
        auc = float("nan")
    return {
        "mean_z": float(np.nanmean(z)),
        "median_z": float(np.nanmedian(z)),
        "max_z": float(np.nanmax(z)),
        "min_z": float(np.nanmin(z)),
        "auc_z_over_depth": auc,
        "mean_robust_z": float(np.nanmean(rz)) if finite_r.any() else float("nan"),
        "windows_z_gt_2": float(np.sum(z > 2.0)),
        "windows_z_gt_3": float(np.sum(z > 3.0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".gmr-cache"))
    parser.add_argument("--num-windows", type=int, default=5)
    parser.add_argument("--probe-dim", type=int, default=8)
    parser.add_argument("--probe-seeds", type=int, default=2)
    parser.add_argument("--reference-nulls", type=int, default=8)
    parser.add_argument("--calibration-nulls", type=int, default=8)
    parser.add_argument("--reflections", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260812)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model_dir = Path(
        snapshot_download(
            repo_id=args.model_id,
            revision=args.revision,
            cache_dir=args.cache,
            allow_patterns=[
                "config.json",
                "model*.safetensors",
                "*.safetensors.index.json",
                "pytorch_model*.bin",
                "pytorch_model*.bin.index.json",
            ],
        )
    )
    architecture, raw_config = cross.load_architecture(model_dir)
    store = cross.FlexibleStore(model_dir)
    selected = gmr.windows(architecture.num_hidden_layers, args.num_windows)
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    layout_kinds: set[str] = set()
    stat_names = list(spectral_statistics(np.asarray([1.0])).keys())

    for left_layer in selected:
        print(f"{args.model_id}: calibrated {left_layer}->{left_layer+1}", flush=True)
        left, left_kind = cross.resolve_and_load(store, architecture, left_layer)
        right, right_kind = cross.resolve_and_load(store, architecture, left_layer + 1)
        layout_kinds.update((left_kind, right_kind))

        real_by_probe: list[np.ndarray] = []
        ref_by_index: list[list[np.ndarray]] = [
            [] for _ in range(args.reference_nulls)
        ]
        cal_by_index: list[list[np.ndarray]] = [
            [] for _ in range(args.calibration_nulls)
        ]

        for probe_index in range(args.probe_seeds):
            probe_seed = args.seed + 1_000_003 * probe_index + 10_007 * left_layer
            probe = gmr.random_probe(
                architecture.hidden_size, args.probe_dim, probe_seed
            )
            real_by_probe.append(
                gmr.moment(
                    gmr.path_features(left, right, probe),
                    architecture.hidden_size,
                )
            )
            for null_index in range(args.reference_nulls):
                seed = (
                    probe_seed
                    + 99_991
                    + 1_299_709 * (null_index + 1)
                )
                ref_by_index[null_index].append(
                    matrix_for_null(
                        left, right, architecture, probe, seed, args.reflections
                    )
                )
            for null_index in range(args.calibration_nulls):
                seed = (
                    probe_seed
                    + 50_000_017
                    + 1_299_709 * (null_index + 1)
                )
                cal_by_index[null_index].append(
                    matrix_for_null(
                        left, right, architecture, probe, seed, args.reflections
                    )
                )
            del probe
            gc.collect()

        M_real = np.mean(np.stack(real_by_probe), axis=0)
        reference_matrices = [
            np.mean(np.stack(matrices), axis=0) for matrices in ref_by_index
        ]
        calibration_matrices = [
            np.mean(np.stack(matrices), axis=0) for matrices in cal_by_index
        ]
        R = np.mean(np.stack(reference_matrices), axis=0)

        real_eigenvalues, real_vectors, diagnostics = gmr.generalized(M_real, R)
        real_stats = spectral_statistics(real_eigenvalues)
        calibration_stats: list[dict[str, float]] = []
        calibration_spectra: list[list[float]] = []
        for M_null in calibration_matrices:
            eigenvalues, _, _ = gmr.generalized(M_null, R)
            calibration_stats.append(spectral_statistics(eigenvalues))
            calibration_spectra.append([float(value) for value in eigenvalues])

        normalized_depth = left_layer / max(
            1, architecture.num_hidden_layers - 2
        )
        row: dict[str, Any] = {
            "model_id": args.model_id,
            "left_layer": left_layer,
            "right_layer": left_layer + 1,
            "normalized_depth": normalized_depth,
            "path_count": int((architecture.num_attention_heads + 1) ** 2),
            "reference_rank": diagnostics["reference_rank"],
            "reference_condition": diagnostics["reference_condition"],
        }
        calibration_payload: dict[str, Any] = {}
        for statistic in stat_names:
            result = calibrate(
                real_stats[statistic],
                [item[statistic] for item in calibration_stats],
            )
            calibration_payload[statistic] = result
            for key, value in result.items():
                row[f"{statistic}_{key}"] = value
        rows.append(row)
        details.append(
            {
                **row,
                "real_generalized_eigenvalues": [
                    float(value) for value in real_eigenvalues
                ],
                "calibration_generalized_eigenvalues": calibration_spectra,
                "calibration": calibration_payload,
                "smallest_relations": gmr.relation_summary(
                    real_eigenvalues,
                    real_vectors,
                    gmr.labels(architecture.num_attention_heads),
                ),
            }
        )
        del (
            left,
            right,
            real_by_probe,
            ref_by_index,
            cal_by_index,
            M_real,
            reference_matrices,
            calibration_matrices,
            R,
            real_eigenvalues,
            real_vectors,
        )
        gc.collect()

    try:
        info = HfApi().model_info(args.model_id)
        parameter_count = int(info.safetensors.total) if info.safetensors else None
        created_at = info.created_at.isoformat() if info.created_at else None
    except Exception:
        parameter_count = None
        created_at = None

    summary = {
        "system": "GMR-v0.3 architecture-calibrated typed OV path geometry",
        "model_id": args.model_id,
        "revision": args.revision,
        "architecture": asdict(architecture),
        "raw_model_type": raw_config.get("model_type"),
        "layout_kinds": sorted(layout_kinds),
        "parameter_count": parameter_count,
        "created_at": created_at,
        "configuration": {
            "num_windows": args.num_windows,
            "probe_dim": args.probe_dim,
            "probe_seeds": args.probe_seeds,
            "reference_nulls": args.reference_nulls,
            "calibration_nulls": args.calibration_nulls,
            "reflections": args.reflections,
            "seed": args.seed,
        },
        "calibrated_profiles": {
            statistic: depth_profile(rows, statistic)
            for statistic in stat_names
        },
        "windows": rows,
        "runtime_seconds": time.time() - started,
        "notes": [
            "Reference and calibration null ensembles are independent.",
            "The primary null preserves GQA V-sharing and each effective head's singular spectrum.",
            "Empirical p-values have coarse resolution determined by calibration_nulls.",
            "OV paths remain a value-channel linear skeleton and omit input-dependent QK patterns.",
        ],
    }
    with (args.output / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (args.output / "details.json").open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
