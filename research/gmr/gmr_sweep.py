#!/usr/bin/env python3
"""Cost-controlled cross-model GMR sweep.

Uses the canonical implementation in gmr_pilot.py but deliberately skips the
expensive leave-one-out generalized eigendecompositions. The output is intended
for cross-model structural cartography, not significance claims.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download

import gmr_pilot as core


def effect_metrics(values: np.ndarray, M: np.ndarray, R: np.ndarray,
                   null_matrices: list[np.ndarray]) -> dict[str, float]:
    metrics = core.spectrum_metrics(values)
    clipped = np.clip(values, 1e-12, None)
    logs = np.log(clipped)
    reference_norm = max(float(np.linalg.norm(R, ord="fro")), 1e-30)
    null_noise = np.asarray([
        np.linalg.norm(sample - R, ord="fro") / reference_norm
        for sample in null_matrices
    ], dtype=float)
    metrics.update({
        "mean_absolute_log_lambda": float(np.mean(np.abs(logs))),
        "stein_loss": float(np.mean(clipped - logs - 1.0)),
        "trace_ratio": float(np.trace(M) / max(float(np.trace(R)), 1e-30)),
        "relative_gram_displacement": float(np.linalg.norm(M - R, ord="fro") / reference_norm),
        "null_reference_noise_mean": float(null_noise.mean()),
        "null_reference_noise_std": float(null_noise.std()),
        "effect_to_null_noise": float(
            (np.linalg.norm(M - R, ord="fro") / reference_norm)
            / max(float(null_noise.mean()), 1e-30)
        ),
    })
    return metrics


def aggregate(rows: list[dict[str, Any]], arch: core.Architecture) -> dict[str, Any]:
    names = sorted({key for row in rows for key, value in row.items()
                    if isinstance(value, (int, float)) and key not in {
                        "left_layer", "right_layer", "probe_seed", "elapsed_seconds"
                    }})
    summary: dict[str, Any] = {
        "architecture": asdict(arch),
        "row_count": len(rows),
        "metrics": {},
        "depth_profile": {},
    }
    for name in names:
        values = np.asarray([float(row[name]) for row in rows if name in row], dtype=float)
        summary["metrics"][name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    for layer in sorted({int(row["left_layer"]) for row in rows}):
        subset = [row for row in rows if int(row["left_layer"]) == layer]
        summary["depth_profile"][str(layer)] = {
            "relative_depth": float(subset[0]["relative_depth"]),
            "relational_deviation_rms_mean": float(np.mean([
                row["relational_deviation_rms"] for row in subset
            ])),
            "lambda_median_mean": float(np.mean([
                row["lambda_median"] for row in subset
            ])),
            "lambda_q05_mean": float(np.mean([
                row["lambda_q05"] for row in subset
            ])),
            "lambda_q95_mean": float(np.mean([
                row["lambda_q95"] for row in subset
            ])),
            "effect_to_null_noise_mean": float(np.mean([
                row["effect_to_null_noise"] for row in subset
            ])),
        }
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--num-windows", type=int, default=3)
    p.add_argument("--sketch-dim", type=int, default=2)
    p.add_argument("--probe-seeds", type=int, default=2)
    p.add_argument("--null-samples", type=int, default=4)
    p.add_argument("--givens-sweeps", type=int, default=10)
    p.add_argument("--seed", type=int, default=20260812)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 4)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model_dir = Path(snapshot_download(
        repo_id=args.model_id,
        revision=args.revision,
        cache_dir=args.cache_dir,
        allow_patterns=["config.json", "model*.safetensors", "*.safetensors.index.json"],
    ))
    store = core.SafeTensorStore(model_dir)
    arch = core.detect_architecture(model_dir, store)
    windows = core.choose_windows(arch.num_hidden_layers, args.num_windows)
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []

    metadata = {
        "system": "GMR cross-model sweep v0.1",
        "model_id": args.model_id,
        "revision": args.revision,
        "architecture": asdict(arch),
        "windows": windows,
        "sketch_dim": args.sketch_dim,
        "probe_seeds": args.probe_seeds,
        "null_samples": args.null_samples,
        "givens_sweeps": args.givens_sweeps,
        "seed": args.seed,
        "scope": "Checkpoint-only adjacent-layer OV path geometry; no inference.",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    for left_layer in windows:
        left = core.load_ov_factors(store, arch, left_layer)
        right = core.load_ov_factors(store, arch, left_layer + 1)
        labels = core.path_labels(left.O.shape[0], right.O.shape[0])
        for probe_index in range(args.probe_seeds):
            local_start = time.time()
            probe_seed = args.seed + 1_000_003 * probe_index + 10_007 * left_layer
            random_probe = core.random_probe(arch.hidden_size, args.sketch_dim, probe_seed)
            M = core.moment_matrix(
                core.build_path_features(left, right, random_probe), arch.hidden_size
            )
            null_matrices = core.build_null_matrices(
                left, right, random_probe, arch.hidden_size,
                args.null_samples, args.givens_sweeps, probe_seed + 99991,
            )
            R = np.mean(np.stack(null_matrices, axis=0), axis=0)
            R = 0.5 * (R + R.T)
            eigenvalues, eigenvectors, diagnostics = core.generalized_spectrum(M, R)
            measures = effect_metrics(eigenvalues, M, R, null_matrices)
            record: dict[str, Any] = {
                "model_id": args.model_id,
                "model_type": arch.model_type,
                "adapter": arch.adapter,
                "hidden_size": arch.hidden_size,
                "num_layers": arch.num_hidden_layers,
                "num_attention_heads": arch.num_attention_heads,
                "num_kv_heads": arch.num_key_value_heads,
                "head_dim": arch.head_dim,
                "left_layer": left_layer,
                "right_layer": left_layer + 1,
                "relative_depth": left_layer / max(arch.num_hidden_layers - 2, 1),
                "probe_seed": probe_seed,
                "path_count": len(labels),
                "reference_rank": int(diagnostics["reference_rank"]),
                "reference_condition": float(diagnostics["reference_condition"]),
                "elapsed_seconds": time.time() - local_start,
                **measures,
            }
            rows.append(record)
            details.append({
                **record,
                "generalized_eigenvalues": eigenvalues.tolist(),
                "smallest_relations": core.summarize_relations(
                    eigenvalues, eigenvectors, labels, count=4, top_terms=12
                ),
            })
            print(
                f"{args.model_id} {left_layer}->{left_layer+1} probe={probe_index} "
                f"q05={measures['lambda_q05']:.4g} "
                f"median={measures['lambda_median']:.4g} "
                f"q95={measures['lambda_q95']:.4g} "
                f"RMS={measures['relational_deviation_rms']:.4g}",
                flush=True,
            )
            del M, R, null_matrices, eigenvalues, eigenvectors, random_probe
            gc.collect()
        del left, right
        gc.collect()

    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "metadata": metadata,
        "aggregate": aggregate(rows, arch),
        "results": details,
        "total_elapsed_seconds": time.time() - started,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "model_id": args.model_id,
        "architecture": asdict(arch),
        "rows": len(rows),
        "elapsed_seconds": summary["total_elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
