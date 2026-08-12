#!/usr/bin/env python3
"""Sector decomposition of GMR-v0.2.

The full typed path space is decomposed without introducing new features:
  * local: I, left-only, and right-only paths;
  * composed: head-to-head paths B_(l+1,j) B_(l,i);
  * full: the original complete path space.

Each sector is evaluated against the corresponding principal submatrix of the
same architecture-matched GQA-preserving orbit-null. This identifies where the
non-null geometry lives while keeping one coherent moment system.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download

import gmr_pilot as core


def sector_indices(left_heads: int, right_heads: int) -> dict[str, np.ndarray]:
    full: list[int] = []
    local: list[int] = []
    composed: list[int] = []
    left_only: list[int] = []
    right_only: list[int] = []
    for right in range(right_heads + 1):
        for left in range(left_heads + 1):
            index = right * (left_heads + 1) + left
            full.append(index)
            if right == 0 or left == 0:
                local.append(index)
            if right > 0 and left > 0:
                composed.append(index)
            if right == 0:
                left_only.append(index)
            if left == 0:
                right_only.append(index)
    return {
        "full": np.asarray(full, dtype=int),
        "local": np.asarray(local, dtype=int),
        "composed": np.asarray(composed, dtype=int),
        "left_only": np.asarray(left_only, dtype=int),
        "right_only": np.asarray(right_only, dtype=int),
    }


def analyze_sector(M: np.ndarray, null_matrices: list[np.ndarray], idx: np.ndarray) -> dict[str, Any]:
    Ms = M[np.ix_(idx, idx)]
    Ns = [matrix[np.ix_(idx, idx)] for matrix in null_matrices]
    R = np.mean(np.stack(Ns, axis=0), axis=0)
    values, _, diagnostics = core.generalized_spectrum(Ms, 0.5 * (R + R.T))
    real_metrics = core.spectrum_metrics(values)
    loo_metrics: list[dict[str, float]] = []
    for held_out, null_matrix in enumerate(Ns):
        others = [m for j, m in enumerate(Ns) if j != held_out]
        reference = np.mean(np.stack(others, axis=0), axis=0)
        null_values, _, _ = core.generalized_spectrum(null_matrix, reference)
        loo_metrics.append(core.spectrum_metrics(null_values))
    return {
        "dimension": int(len(idx)),
        "reference_diagnostics": diagnostics,
        "metrics": real_metrics,
        "null_calibration": core.calibrate_metrics(real_metrics, loo_metrics),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--cache-dir", type=Path, default=Path(".gmr-cache"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-windows", type=int, default=5)
    p.add_argument("--sketch-dim", type=int, default=4)
    p.add_argument("--probe-seeds", type=int, default=3)
    p.add_argument("--null-samples", type=int, default=12)
    p.add_argument("--givens-sweeps", type=int, default=14)
    p.add_argument("--seed", type=int, default=20260812)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 4)))
    np.random.seed(args.seed)
    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(snapshot_download(
        repo_id=args.model_id,
        revision=args.revision,
        cache_dir=args.cache_dir,
        allow_patterns=["config.json", "model*.safetensors", "*.safetensors.index.json"],
    ))
    store = core.SafeTensorStore(model_dir)
    architecture = core.detect_architecture(model_dir, store)
    windows = core.choose_windows(architecture.num_hidden_layers, args.num_windows)
    metadata = {
        "system": "GMR-v0.2 sector decomposition",
        "model_id": args.model_id,
        "revision": args.revision,
        "architecture": asdict(architecture),
        "windows": windows,
        "settings": {
            "sketch_dim": args.sketch_dim,
            "probe_seeds": args.probe_seeds,
            "null_samples": args.null_samples,
            "givens_sweeps": args.givens_sweeps,
            "seed": args.seed,
        },
        "epistemic_note": "Sectors are principal subspaces of one typed path moment system, not concatenated independent feature systems.",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    started = time.time()
    for window_index, left_layer in enumerate(windows):
        left = core.load_ov_factors(store, architecture, left_layer)
        right = core.load_ov_factors(store, architecture, left_layer + 1)
        sectors = sector_indices(left.O.shape[0], right.O.shape[0])
        for probe_index in range(args.probe_seeds):
            local_start = time.time()
            probe_seed = args.seed + 1_000_003 * probe_index + 10_007 * left_layer
            probe = core.random_probe(architecture.hidden_size, args.sketch_dim, probe_seed)
            M = core.moment_matrix(core.build_path_features(left, right, probe), architecture.hidden_size)
            null_matrices = core.build_null_matrices(
                left, right, probe, architecture.hidden_size,
                args.null_samples, args.givens_sweeps, probe_seed + 99991,
            )
            payload: dict[str, Any] = {
                "left_layer": left_layer,
                "right_layer": left_layer + 1,
                "probe_seed": probe_seed,
                "sectors": {},
                "elapsed_seconds": 0.0,
            }
            for sector_name, indices in sectors.items():
                result = analyze_sector(M, null_matrices, indices)
                payload["sectors"][sector_name] = result
                row: dict[str, Any] = {
                    "model_id": args.model_id,
                    "left_layer": left_layer,
                    "right_layer": left_layer + 1,
                    "probe_seed": probe_seed,
                    "sector": sector_name,
                    "dimension": result["dimension"],
                }
                row.update(result["metrics"])
                for metric_name, calibration in result["null_calibration"].items():
                    row[f"z_{metric_name}"] = calibration["z_score"]
                    row[f"cdf_{metric_name}"] = calibration["empirical_cdf"]
                rows.append(row)
            payload["elapsed_seconds"] = time.time() - local_start
            stem = f"layers_{left_layer:02d}_{left_layer+1:02d}_probe_{probe_index:02d}.json"
            (args.output_dir / stem).write_text(json.dumps(payload, indent=2), encoding="utf-8")
            full_rms = payload["sectors"]["full"]["metrics"]["relational_deviation_rms"]
            local_rms = payload["sectors"]["local"]["metrics"]["relational_deviation_rms"]
            comp_rms = payload["sectors"]["composed"]["metrics"]["relational_deviation_rms"]
            print(
                f"[{window_index+1}/{len(windows)}] {left_layer}->{left_layer+1} "
                f"probe {probe_index+1}: full={full_rms:.4g}, local={local_rms:.4g}, composed={comp_rms:.4g}",
                flush=True,
            )
            del probe, M, null_matrices
            gc.collect()
        del left, right
        gc.collect()

    with (args.output_dir / "sector_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, Any] = {
        "model_id": args.model_id,
        "architecture": asdict(architecture),
        "windows": windows,
        "sectors": {},
        "total_elapsed_seconds": time.time() - started,
    }
    for sector in sorted({row["sector"] for row in rows}):
        subset = [row for row in rows if row["sector"] == sector]
        summary["sectors"][sector] = {}
        for metric in ("relational_deviation_rms", "relational_surplus", "relational_amplification", "lambda_median", "lambda_q05", "lambda_q95"):
            values = np.asarray([row[metric] for row in subset], dtype=float)
            summary["sectors"][sector][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "median": float(np.median(values)),
            }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
