#!/usr/bin/env python3
"""GMR-v0.4 with full-dimensional orthogonal nulls.

The earlier experimental null used a small product of Householder reflections.
For k << d, rank(Q-I) <= k, so that transform does not randomise the full
residual space. This version replaces it with exact orthogonal butterfly
transforms built from random permutations and disjoint random Givens rotations.
Every round acts on all coordinates, and repeated rounds provide efficient
full-dimensional mixing in O(rounds * d * r).

Primary null: GQA-group conjugacy.
For every KV group g, use one orthogonal Q_g and transform all query heads in
that group as B_h -> Q_g B_h Q_g^T. This preserves:
- shared V factors within the GQA group;
- each head's complete orthogonal-conjugacy invariants;
- all within-group joint relations under a common coordinate change.
It randomises relative orientation between groups and between adjacent layers.

Secondary null: GQA-factor orbit.
B_h -> P_h B_h Q_g^T, preserving shared V and singular values, but destroying
more within-group organization. It is useful as a sensitivity analysis.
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
from typing import Any, Literal

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download

import gmr_pilot as gmr
import gmr_cross_model as cross


ButterflySpec = list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
NullMode = Literal["group_conjugacy", "gqa_factor"]


def make_butterfly_spec(
    d: int, rounds: int, generator: torch.Generator
) -> ButterflySpec:
    spec: ButterflySpec = []
    pairs = d // 2
    for _ in range(rounds):
        permutation = torch.randperm(d, generator=generator)
        theta = 2.0 * math.pi * torch.rand(pairs, generator=generator)
        spec.append((permutation, torch.cos(theta), torch.sin(theta)))
    return spec


def apply_butterfly(matrix: torch.Tensor, spec: ButterflySpec) -> torch.Tensor:
    """Apply an implicit exact orthogonal map to rows of [d, k] matrix."""
    result = matrix.clone()
    d = result.shape[0]
    pairs = d // 2
    even = 2 * pairs
    for permutation, cosine, sine in spec:
        result = result[permutation].contiguous()
        if pairs:
            a = result[:even:2].clone()
            b = result[1:even:2].clone()
            c = cosine[:, None]
            s = sine[:, None]
            result[:even:2] = c * a + s * b
            result[1:even:2] = -s * a + c * b
    return result


def group_conjugacy_randomize(
    factors: gmr.Factors,
    architecture: gmr.Architecture,
    generator: torch.Generator,
    rounds: int,
) -> gmr.Factors:
    O, V = factors.O.clone(), factors.V.clone()
    group_size = architecture.q_per_kv
    d = architecture.hidden_size
    r = architecture.head_dim
    for kv_head in range(architecture.num_key_value_heads):
        start = kv_head * group_size
        end = (kv_head + 1) * group_size
        spec = make_butterfly_spec(d, rounds, generator)
        # Apply the same Q_g to all O heads in this KV group.
        block = O[start:end].permute(1, 0, 2).reshape(d, group_size * r)
        block = apply_butterfly(block, spec)
        O[start:end] = block.reshape(d, group_size, r).permute(1, 0, 2)
        # Shared V factor receives Q_g^T on the right. Apply Q_g to V^T.
        shared_v_t = apply_butterfly(V[start].T, spec)
        shared_v = shared_v_t.T.contiguous()
        for head in range(start, end):
            V[head].copy_(shared_v)
    return gmr.Factors(O=O, V=V)


def gqa_factor_randomize(
    factors: gmr.Factors,
    architecture: gmr.Architecture,
    generator: torch.Generator,
    rounds: int,
) -> gmr.Factors:
    O, V = factors.O.clone(), factors.V.clone()
    h = architecture.num_attention_heads
    d = architecture.hidden_size
    group_size = architecture.q_per_kv
    # Independent output orientation for each query head.
    for head in range(h):
        O[head] = apply_butterfly(
            O[head], make_butterfly_spec(d, rounds, generator)
        )
    # Shared input orientation per KV group.
    for kv_head in range(architecture.num_key_value_heads):
        start = kv_head * group_size
        end = (kv_head + 1) * group_size
        spec = make_butterfly_spec(d, rounds, generator)
        shared_v = apply_butterfly(V[start].T, spec).T.contiguous()
        for head in range(start, end):
            V[head].copy_(shared_v)
    return gmr.Factors(O=O, V=V)


def randomize(
    factors: gmr.Factors,
    architecture: gmr.Architecture,
    generator: torch.Generator,
    rounds: int,
    mode: NullMode,
) -> gmr.Factors:
    if mode == "group_conjugacy":
        return group_conjugacy_randomize(
            factors, architecture, generator, rounds
        )
    if mode == "gqa_factor":
        return gqa_factor_randomize(factors, architecture, generator, rounds)
    raise ValueError(mode)


def null_matrix(
    left: gmr.Factors,
    right: gmr.Factors,
    architecture: gmr.Architecture,
    probe: torch.Tensor,
    seed: int,
    rounds: int,
    mode: NullMode,
) -> np.ndarray:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    nl = randomize(left, architecture, generator, rounds, mode)
    nr = randomize(right, architecture, generator, rounds, mode)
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
    return {
        "real": float(real),
        "null_mean": mean,
        "null_std": std,
        "null_median": median,
        "null_mad": mad,
        "z": float((real - mean) / std) if std > 1e-12 else float("nan"),
        "robust_z": float((real - median) / robust_scale)
        if robust_scale > 1e-12
        else float("nan"),
        "empirical_percentile": float(
            (1.0 + np.sum(x <= real)) / (len(x) + 1.0)
        ),
        "empirical_upper_p": float(
            (1.0 + np.sum(x >= real)) / (len(x) + 1.0)
        ),
    }


def depth_profile(rows: list[dict[str, Any]], statistic: str) -> dict[str, float]:
    ordered = sorted(rows, key=lambda row: row["normalized_depth"])
    x = np.asarray([row["normalized_depth"] for row in ordered], dtype=float)
    z = np.asarray([row[f"{statistic}_z"] for row in ordered], dtype=float)
    return {
        "mean_z": float(np.nanmean(z)),
        "median_z": float(np.nanmedian(z)),
        "max_z": float(np.nanmax(z)),
        "min_z": float(np.nanmin(z)),
        "auc_z_over_depth": float(np.trapezoid(z, x)) if len(z) > 1 else float(z[0]),
    }


def self_test() -> None:
    generator = torch.Generator().manual_seed(11)
    d, r = 64, 7
    matrix = torch.randn((d, r), generator=generator)
    spec = make_butterfly_spec(d, 8, generator)
    transformed = apply_butterfly(matrix, spec)
    assert torch.allclose(
        matrix.T @ matrix,
        transformed.T @ transformed,
        atol=3e-4,
        rtol=3e-4,
    )
    architecture = gmr.Architecture("test", d, 2, 4, 2, 8)
    factors = gmr.Factors(
        O=torch.randn((4, d, 8), generator=generator),
        V=torch.cat(
            [
                torch.randn((1, 8, d), generator=generator).repeat(2, 1, 1),
                torch.randn((1, 8, d), generator=generator).repeat(2, 1, 1),
            ],
            dim=0,
        ),
    )
    randomized = group_conjugacy_randomize(
        factors, architecture, generator, rounds=8
    )
    for head in range(4):
        before = torch.linalg.svdvals(factors.O[head] @ factors.V[head])
        after = torch.linalg.svdvals(
            randomized.O[head] @ randomized.V[head]
        )
        assert torch.allclose(before, after, atol=3e-3, rtol=3e-3)
    assert torch.allclose(randomized.V[0], randomized.V[1])
    assert torch.allclose(randomized.V[2], randomized.V[3])
    # Full-dimensional mixing check: Q-I should have high numerical rank.
    identity = torch.eye(d)
    Q = apply_butterfly(identity, spec)
    rank = int(torch.linalg.matrix_rank(Q - identity, tol=1e-5))
    assert rank > int(0.8 * d), rank
    print("GMR-v0.4 self-test passed; rank(Q-I)=", rank)


def run_model(args: argparse.Namespace) -> dict[str, Any]:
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
    stat_names = list(spectral_statistics(np.asarray([1.0])).keys())
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    layout_kinds: set[str] = set()

    for left_layer in selected:
        print(
            f"{args.model_id} [{args.null_mode}]: "
            f"{left_layer}->{left_layer+1}",
            flush=True,
        )
        left, left_kind = cross.resolve_and_load(store, architecture, left_layer)
        right, right_kind = cross.resolve_and_load(
            store, architecture, left_layer + 1
        )
        layout_kinds.update((left_kind, right_kind))
        real_by_probe: list[np.ndarray] = []
        ref_by_index: list[list[np.ndarray]] = [
            [] for _ in range(args.reference_nulls)
        ]
        cal_by_index: list[list[np.ndarray]] = [
            [] for _ in range(args.calibration_nulls)
        ]
        for probe_index in range(args.probe_seeds):
            probe_seed = (
                args.seed + 1_000_003 * probe_index + 10_007 * left_layer
            )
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
                ref_by_index[null_index].append(
                    null_matrix(
                        left,
                        right,
                        architecture,
                        probe,
                        seed=probe_seed + 99_991 + 1_299_709 * (null_index + 1),
                        rounds=args.butterfly_rounds,
                        mode=args.null_mode,
                    )
                )
            for null_index in range(args.calibration_nulls):
                cal_by_index[null_index].append(
                    null_matrix(
                        left,
                        right,
                        architecture,
                        probe,
                        seed=probe_seed
                        + 50_000_017
                        + 1_299_709 * (null_index + 1),
                        rounds=args.butterfly_rounds,
                        mode=args.null_mode,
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
            calibration_spectra.append([float(v) for v in eigenvalues])

        row: dict[str, Any] = {
            "model_id": args.model_id,
            "left_layer": left_layer,
            "right_layer": left_layer + 1,
            "normalized_depth": left_layer
            / max(1, architecture.num_hidden_layers - 2),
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
                    float(v) for v in real_eigenvalues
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
        "system": "GMR-v0.4 full-dimensional orthogonal-null typed OV path geometry",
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
            "butterfly_rounds": args.butterfly_rounds,
            "null_mode": args.null_mode,
            "seed": args.seed,
        },
        "calibrated_profiles": {
            statistic: depth_profile(rows, statistic)
            for statistic in stat_names
        },
        "windows": rows,
        "notes": [
            "Reference and calibration ensembles are independent.",
            "Butterfly transforms are exactly orthogonal up to floating-point error and mix all residual coordinates.",
            "The group-conjugacy null preserves GQA sharing and within-group joint orthogonal-conjugacy structure.",
            "OV paths omit input-dependent QK attention patterns.",
        ],
    }
    return {"summary": summary, "details": details, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".gmr-cache"))
    parser.add_argument("--num-windows", type=int, default=5)
    parser.add_argument("--probe-dim", type=int, default=12)
    parser.add_argument("--probe-seeds", type=int, default=3)
    parser.add_argument("--reference-nulls", type=int, default=12)
    parser.add_argument("--calibration-nulls", type=int, default=12)
    parser.add_argument("--butterfly-rounds", type=int, default=10)
    parser.add_argument(
        "--null-mode",
        choices=["group_conjugacy", "gqa_factor"],
        default="group_conjugacy",
    )
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.self_test:
        self_test()
        return 0
    if not args.model_id or args.output is None:
        parser.error("--model-id and --output are required unless --self-test")
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = run_model(args)
    result["summary"]["runtime_seconds"] = time.time() - started
    with (args.output / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(result["summary"], f, indent=2)
    with (args.output / "details.json").open("w", encoding="utf-8") as f:
        json.dump(result["details"], f, indent=2)
    with (args.output / "metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])
    print(json.dumps(result["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
