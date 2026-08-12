#!/usr/bin/env python3
"""GMR-v0.3 with a GQA-preserving, globally mixing orbit null.

This runner imports the typed adjacent-layer OV path implementation from
`gmr_pilot.py`, but replaces the first pilot's weak per-query-head Householder
null. The new null:

1. detects query-head groups that share an identical V projection;
2. applies one common orthogonal conjugation to every effective OV operator in
   each group, preserving the GQA sharing constraint and all within-group joint
   relations up to common conjugacy;
3. uses repeated random pairwise Givens stages, which mix the full residual
   space rather than changing only a low-dimensional subspace.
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

import numpy as np
import torch
from huggingface_hub import snapshot_download

import gmr_pilot as core


def shared_v_groups(factors: core.Factors) -> list[list[int]]:
    """Recover exact GQA groups from replicated V factors."""
    groups: list[list[int]] = []
    used: set[int] = set()
    for i in range(factors.V.shape[0]):
        if i in used:
            continue
        group = [j for j in range(i, factors.V.shape[0])
                 if j not in used and torch.equal(factors.V[i], factors.V[j])]
        used.update(group)
        groups.append(group)
    return groups


def rotate_group_in_place(
    O: torch.Tensor,
    V: torch.Tensor,
    heads: list[int],
    generator: torch.Generator,
    sweeps: int,
) -> None:
    """Apply B_h -> Q B_h Q^T for one V-sharing head group.

    Q is an implicit product of random pairwise Givens rotations. Each sweep
    pairs every residual coordinate once after a random permutation. Repeated
    sweeps produce global mixing while remaining exactly orthogonal up to
    floating-point roundoff.
    """
    d = O.shape[1]
    v_shared = V[heads[0]].clone()
    o_group = O[heads].clone()

    for _ in range(sweeps):
        perm = torch.randperm(d, generator=generator)
        pair_count = d // 2
        a = perm[:2 * pair_count:2]
        b = perm[1:2 * pair_count:2]
        theta = 2.0 * math.pi * torch.rand(pair_count, generator=generator)
        c, s = torch.cos(theta), torch.sin(theta)

        oa, ob = o_group[:, a, :].clone(), o_group[:, b, :].clone()
        o_group[:, a, :] = c[None, :, None] * oa - s[None, :, None] * ob
        o_group[:, b, :] = s[None, :, None] * oa + c[None, :, None] * ob

        va, vb = v_shared[:, a].clone(), v_shared[:, b].clone()
        v_shared[:, a] = c[None, :] * va - s[None, :] * vb
        v_shared[:, b] = s[None, :] * va + c[None, :] * vb

    O[heads] = o_group
    for head in heads:
        V[head] = v_shared


def group_conjugate(
    factors: core.Factors,
    generator: torch.Generator,
    sweeps: int,
) -> core.Factors:
    O, V = factors.O.clone(), factors.V.clone()
    for heads in shared_v_groups(factors):
        rotate_group_in_place(O, V, heads, generator, sweeps)
    return core.Factors(O=O, V=V)


def orbit_reference(
    left: core.Factors,
    right: core.Factors,
    probe: torch.Tensor,
    hidden_size: int,
    null_samples: int,
    mixing_sweeps: int,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    accumulator: np.ndarray | None = None
    diagnostics: list[dict[str, float]] = []
    for sample in range(null_samples):
        generator = torch.Generator().manual_seed(seed + 104729 * (sample + 1))
        null_left = group_conjugate(left, generator, mixing_sweeps)
        null_right = group_conjugate(right, generator, mixing_sweeps)
        matrix = core.gram(
            core.path_features(null_left, null_right, probe), hidden_size
        )
        accumulator = matrix if accumulator is None else accumulator + matrix
        diagnostics.append({
            "sample": float(sample),
            "trace": float(np.trace(matrix)),
            "frobenius": float(np.linalg.norm(matrix, ord="fro")),
        })
        del null_left, null_right, matrix
        gc.collect()
    reference = accumulator / null_samples
    return (reference + reference.T) / 2, diagnostics


def extended_metrics(eigenvalues: np.ndarray) -> dict[str, float]:
    out = core.metrics(eigenvalues)
    values = np.clip(eigenvalues, 1e-12, None)
    logs = np.log(values)
    out.update({
        "mean_absolute_log_lambda": float(np.mean(np.abs(logs))),
        "stein_loss": float(np.mean(values - logs - 1.0)),
        "spectral_wasserstein_log_to_identity": float(np.sqrt(np.mean(logs ** 2))),
    })
    return out


def self_test() -> None:
    torch.manual_seed(8)
    d, h, r = 32, 4, 5
    # Heads 0-1 and 2-3 share V, mimicking two GQA groups.
    v0, v1 = torch.randn(r, d), torch.randn(r, d)
    factors = core.Factors(
        O=torch.randn(h, d, r),
        V=torch.stack([v0, v0, v1, v1]),
    )
    groups = shared_v_groups(factors)
    assert groups == [[0, 1], [2, 3]], groups
    before = [torch.linalg.svdvals(factors.O[i] @ factors.V[i]) for i in range(h)]
    transformed = group_conjugate(
        factors, torch.Generator().manual_seed(99), sweeps=8
    )
    after = [torch.linalg.svdvals(transformed.O[i] @ transformed.V[i]) for i in range(h)]
    assert torch.equal(transformed.V[0], transformed.V[1])
    assert torch.equal(transformed.V[2], transformed.V[3])
    for a, b in zip(before, after):
        assert torch.allclose(a, b, atol=2e-3, rtol=2e-3)
    assert not torch.allclose(factors.V[0], transformed.V[0])
    print("GQA-preserving group-null self-test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--out", type=Path, default=Path("gmr-output-v03"))
    parser.add_argument("--cache", type=Path, default=Path(".gmr-cache"))
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--probe-dim", type=int, default=3)
    parser.add_argument("--probe-seeds", type=int, default=3)
    parser.add_argument("--null-samples", type=int, default=8)
    parser.add_argument("--mixing-sweeps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    if args.self_test:
        self_test()
        return

    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    root = args.local or Path(snapshot_download(
        args.model_id,
        revision=args.revision,
        cache_dir=args.cache,
        allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"],
    ))
    arch = core.architecture(root)
    store = core.TensorStore(root)
    windows = core.choose_windows(arch.num_hidden_layers, args.windows)
    labels = core.path_labels(arch.num_attention_heads)
    rows: list[dict] = []
    results: list[dict] = []
    started = time.time()

    metadata = {
        "system": "GMR-v0.3 typed adjacent-layer OV paths",
        "null": "GQA-preserving group orthogonal conjugation",
        "orthogonal_mixer": "random pairwise Givens sweeps",
        "model_id": args.model_id,
        "revision": args.revision,
        "architecture": asdict(arch),
        "windows": windows,
        "probe_dim": args.probe_dim,
        "probe_seeds": args.probe_seeds,
        "null_samples": args.null_samples,
        "mixing_sweeps": args.mixing_sweeps,
        "seed": args.seed,
        "notes": "No inference. Null preserves exact GQA V-sharing groups and within-group joint structure up to common conjugacy.",
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2))

    for layer in windows:
        print(f"layers {layer}->{layer + 1}", flush=True)
        left = core.load_factors(store, arch, layer)
        right = core.load_factors(store, arch, layer + 1)
        group_counts = (len(shared_v_groups(left)), len(shared_v_groups(right)))

        for probe_index in range(args.probe_seeds):
            local_start = time.time()
            seed = args.seed + 10007 * layer + 1000003 * probe_index
            random_probe = core.probe(arch.hidden_size, args.probe_dim, seed)
            M = core.gram(core.path_features(left, right, random_probe), arch.hidden_size)
            R, null_diag = orbit_reference(
                left, right, random_probe, arch.hidden_size,
                args.null_samples, args.mixing_sweeps, seed + 99991,
            )
            eigenvalues, eigenvectors, rank, condition = core.generalized(M, R)
            measures = extended_metrics(eigenvalues)
            record = {
                "model_id": args.model_id,
                "left_layer": layer,
                "right_layer": layer + 1,
                "relative_depth": layer / max(arch.num_hidden_layers - 2, 1),
                "probe_seed": seed,
                "path_count": len(labels),
                "left_v_groups": group_counts[0],
                "right_v_groups": group_counts[1],
                "reference_rank": rank,
                "reference_condition": condition,
                "elapsed_seconds": time.time() - local_start,
                **measures,
            }
            rows.append(record)
            results.append({
                **record,
                "eigenvalues": eigenvalues.tolist(),
                "smallest_relations": core.relation_summary(
                    eigenvalues, eigenvectors, labels
                ),
                "null_diagnostics": null_diag,
            })
            print(
                f"  probe {probe_index}: q05={measures['lambda_q05']:.4g} "
                f"median={measures['lambda_median']:.4g} "
                f"q95={measures['lambda_q95']:.4g}",
                flush=True,
            )
            np.savez_compressed(
                args.out / f"layers_{layer:02d}_{layer + 1:02d}_probe_{probe_index}.npz",
                M=M,
                R=R,
                eigenvalues=eigenvalues,
                eigenvectors=eigenvectors[:, :min(16, eigenvectors.shape[1])],
                labels=np.asarray(labels),
            )

        del left, right
        gc.collect()

    with (args.out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "metadata": metadata,
        "elapsed_seconds": time.time() - started,
        "results": results,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "model": args.model_id,
        "elapsed_seconds": summary["elapsed_seconds"],
        "rows": len(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
