#!/usr/bin/env python3
"""Robustness audit for the GMR-v0.2 Qwen pilot.

This runner strengthens the initial pilot in three ways:
1. larger random sketches and repeated probes;
2. more orbit-null samples and deeper Householder mixing;
3. two distinct nulls:
   - head-conjugacy null: preserves each effective OV operator up to orthogonal
     conjugacy, but does not preserve GQA sharing;
   - GQA-factor null: preserves the shared V factor within each KV group and
     each effective head's singular spectrum, while randomising input/output
     residual orientations.

The comparison is designed to separate learned relational organization from
relations mechanically induced by grouped-query attention.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download

import gmr_pilot as gmr


def _normal_vectors(count: int, d: int, generator: torch.Generator) -> torch.Tensor:
    u = torch.randn((count, d), generator=generator)
    return u / torch.linalg.vector_norm(u, dim=1, keepdim=True).clamp_min(1e-12)


def _left_reflections(matrix: torch.Tensor, vectors: torch.Tensor) -> None:
    for u in vectors:
        matrix -= 2.0 * torch.outer(u, torch.mv(matrix.T, u))


def _right_reflections(matrix: torch.Tensor, vectors: torch.Tensor) -> None:
    for u in vectors:
        matrix -= 2.0 * torch.outer(torch.mv(matrix, u), u)


def gqa_factor_randomize(
    factors: gmr.Factors,
    architecture: gmr.Architecture,
    generator: torch.Generator,
    reflections: int,
) -> gmr.Factors:
    """Preserve GQA sharing while randomising residual input/output frames.

    O_h' = P_h O_h and V_g' = V_g Q_g^T, with orthogonal P_h, Q_g.
    Thus each B_h'=P_h B_h Q_g^T preserves rank and singular values, and all
    query heads in a KV group retain exactly the same transformed V factor.
    """
    O, V = factors.O.clone(), factors.V.clone()
    h, d, _ = O.shape
    group = architecture.q_per_kv

    for head in range(h):
        vectors = _normal_vectors(reflections, d, generator)
        _left_reflections(O[head], vectors)

    for kv_head in range(architecture.num_key_value_heads):
        vectors = _normal_vectors(reflections, d, generator)
        start, end = kv_head * group, (kv_head + 1) * group
        for q_head in range(start, end):
            _right_reflections(V[q_head], vectors)

    return gmr.Factors(O=O, V=V)


def build_reference(
    left: gmr.Factors,
    right: gmr.Factors,
    architecture: gmr.Architecture,
    probe: torch.Tensor,
    samples: int,
    reflections: int,
    seed: int,
    mode: str,
) -> np.ndarray:
    matrices: list[np.ndarray] = []
    for sample in range(samples):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + 104729 * (sample + 1))
        if mode == "conjugacy":
            nl = gmr.conjugate(left, generator, reflections)
            nr = gmr.conjugate(right, generator, reflections)
        elif mode == "gqa_factor":
            nl = gqa_factor_randomize(left, architecture, generator, reflections)
            nr = gqa_factor_randomize(right, architecture, generator, reflections)
        else:
            raise ValueError(mode)
        matrices.append(
            gmr.moment(
                gmr.path_features(nl, nr, probe), architecture.hidden_size
            )
        )
        del nl, nr
        gc.collect()
    reference = np.mean(np.stack(matrices), axis=0)
    return 0.5 * (reference + reference.T)


def subspace_similarity(a: np.ndarray, b: np.ndarray, q: int) -> dict[str, float]:
    q = min(q, a.shape[1], b.shape[1])
    qa, _ = np.linalg.qr(a[:, :q])
    qb, _ = np.linalg.qr(b[:, :q])
    cosines = np.linalg.svd(qa.T @ qb, compute_uv=False)
    cosines = np.clip(cosines, 0.0, 1.0)
    return {
        "q": float(q),
        "mean_cosine": float(cosines.mean()),
        "minimum_cosine": float(cosines.min()),
        "mean_cosine_squared": float(np.mean(cosines**2)),
        "projector_distance": float(
            math.sqrt(max(0.0, 2.0 * q - 2.0 * np.sum(cosines**2)))
        ),
    }


def pairwise_stability(
    eigenvalues: list[np.ndarray], eigenvectors: list[np.ndarray]
) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    for i in range(len(eigenvalues)):
        for j in range(i + 1, len(eigenvalues)):
            li = np.clip(eigenvalues[i], 1e-12, None)
            lj = np.clip(eigenvalues[j], 1e-12, None)
            item: dict[str, Any] = {
                "probe_i": i,
                "probe_j": j,
                "log_spectrum_rmse": float(np.sqrt(np.mean((np.log(li)-np.log(lj))**2))),
                "spectrum_correlation": float(np.corrcoef(np.log(li), np.log(lj))[0, 1]),
                "subspaces": {},
            }
            for q in (4, 8, 16, 32):
                item["subspaces"][str(q)] = subspace_similarity(
                    eigenvectors[i], eigenvectors[j], q
                )
            pairs.append(item)
    return {"pairs": pairs}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, default=Path("gmr-robust-output"))
    parser.add_argument("--cache", type=Path, default=Path(".gmr-cache"))
    parser.add_argument("--num-windows", type=int, default=5)
    parser.add_argument("--probe-dim", type=int, default=16)
    parser.add_argument("--probe-seeds", type=int, default=3)
    parser.add_argument("--null-samples", type=int, default=12)
    parser.add_argument("--reflections", type=int, default=16)
    parser.add_argument("--save-vectors", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260812)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    np.random.seed(args.seed)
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
            ],
        )
    )
    architecture = gmr.load_architecture(model_dir)
    store = gmr.SafeTensorStore(model_dir)
    selected_windows = gmr.windows(
        architecture.num_hidden_layers, args.num_windows
    )
    names = np.asarray(gmr.labels(architecture.num_attention_heads))

    report: dict[str, Any] = {
        "system": "GMR-v0.2 robustness audit with dual orbit nulls",
        "model_id": args.model_id,
        "revision": args.revision,
        "architecture": asdict(architecture),
        "configuration": {
            "num_windows": args.num_windows,
            "probe_dim": args.probe_dim,
            "probe_seeds": args.probe_seeds,
            "null_samples": args.null_samples,
            "reflections": args.reflections,
            "save_vectors": args.save_vectors,
            "seed": args.seed,
        },
        "windows": [],
    }

    for window_index, left_layer in enumerate(selected_windows):
        print(
            f"window {window_index+1}/{len(selected_windows)}: "
            f"{left_layer}->{left_layer+1}",
            flush=True,
        )
        left = gmr.load_factors(store, architecture, left_layer)
        right = gmr.load_factors(store, architecture, left_layer + 1)

        mode_data: dict[str, dict[str, list[np.ndarray]]] = {
            mode: {"M": [], "R": [], "lambda": [], "vectors": []}
            for mode in ("conjugacy", "gqa_factor")
        }
        probe_records: list[dict[str, Any]] = []

        for probe_index in range(args.probe_seeds):
            probe_seed = args.seed + 1_000_003 * probe_index + 10_007 * left_layer
            probe = gmr.random_probe(
                architecture.hidden_size, args.probe_dim, probe_seed
            )
            M = gmr.moment(
                gmr.path_features(left, right, probe), architecture.hidden_size
            )

            record: dict[str, Any] = {
                "probe_index": probe_index,
                "probe_seed": probe_seed,
                "modes": {},
            }
            for mode_index, mode in enumerate(("conjugacy", "gqa_factor")):
                R = build_reference(
                    left=left,
                    right=right,
                    architecture=architecture,
                    probe=probe,
                    samples=args.null_samples,
                    reflections=args.reflections,
                    seed=probe_seed + 99_991 + 10_000_019 * mode_index,
                    mode=mode,
                )
                lam, vec, diagnostics = gmr.generalized(M, R)
                mode_data[mode]["M"].append(M)
                mode_data[mode]["R"].append(R)
                mode_data[mode]["lambda"].append(lam)
                mode_data[mode]["vectors"].append(vec)
                record["modes"][mode] = {
                    "metrics": gmr.metrics(lam),
                    "diagnostics": diagnostics,
                    "smallest_relations": gmr.relation_summary(
                        lam, vec, names.tolist()
                    ),
                }
                np.savez_compressed(
                    args.output
                    / f"window_{left_layer:02d}_{left_layer+1:02d}_"
                      f"probe_{probe_index:02d}_{mode}.npz",
                    M=M,
                    R=R,
                    generalized_eigenvalues=lam,
                    generalized_eigenvectors=vec[:, : args.save_vectors],
                    path_labels=names,
                )
            probe_records.append(record)
            del probe, M
            gc.collect()

        aggregate: dict[str, Any] = {}
        for mode in ("conjugacy", "gqa_factor"):
            M_bar = np.mean(np.stack(mode_data[mode]["M"]), axis=0)
            R_bar = np.mean(np.stack(mode_data[mode]["R"]), axis=0)
            lam_bar, vec_bar, diagnostics_bar = gmr.generalized(M_bar, R_bar)
            aggregate[mode] = {
                "metrics": gmr.metrics(lam_bar),
                "diagnostics": diagnostics_bar,
                "smallest_relations": gmr.relation_summary(
                    lam_bar, vec_bar, names.tolist()
                ),
                "probe_stability": pairwise_stability(
                    mode_data[mode]["lambda"], mode_data[mode]["vectors"]
                ),
            }
            np.savez_compressed(
                args.output
                / f"window_{left_layer:02d}_{left_layer+1:02d}_aggregate_{mode}.npz",
                M=M_bar,
                R=R_bar,
                generalized_eigenvalues=lam_bar,
                generalized_eigenvectors=vec_bar[:, : args.save_vectors],
                path_labels=names,
            )

        report["windows"].append(
            {
                "left_layer": left_layer,
                "right_layer": left_layer + 1,
                "probes": probe_records,
                "aggregate": aggregate,
            }
        )
        del left, right, mode_data
        gc.collect()

    report["runtime_seconds"] = time.time() - started
    report["epistemic_notes"] = [
        "Finite Householder products are a structured approximation, not exact Haar draws.",
        "The conjugacy null preserves each effective B_h up to orthogonal conjugacy but breaks GQA V-sharing.",
        "The GQA-factor null preserves V-sharing and each B_h singular spectrum but not its eigenvalue structure.",
        "OV paths remain a value-channel linear skeleton and do not include input-dependent QK attention patterns.",
    ]
    with (args.output / "robust_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
