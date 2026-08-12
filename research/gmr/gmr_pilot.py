#!/usr/bin/env python3
"""GMR-v0.2: typed adjacent-layer OV path geometry.

Reads Transformer checkpoints without inference. For selected adjacent attention
layers it constructs all residual/head paths, estimates their moment geometry,
and compares it with an architecture-matched structured orthogonal orbit null.

Initial adapters:
  * Llama/Qwen/Mistral/Gemma-style separate v_proj and o_proj
  * GPT-NeoX/Pythia-style fused query_key_value and dense
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


@dataclass(frozen=True)
class Architecture:
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    adapter: str

    @property
    def q_per_kv(self) -> int:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must divide by num_key_value_heads")
        return self.num_attention_heads // self.num_key_value_heads


@dataclass
class Factors:
    O: torch.Tensor  # [Hq, d, r]
    V: torch.Tensor  # [Hq, r, d], B_h = O[h] @ V[h]
    group_size: int


class SafeTensorStore:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.weight_map: dict[str, str] = {}
        index_files = sorted(model_dir.glob("*.safetensors.index.json"))
        if index_files:
            with index_files[0].open("r", encoding="utf-8") as handle:
                self.weight_map = dict(json.load(handle)["weight_map"])
        else:
            files = sorted(model_dir.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"No safetensors files in {model_dir}")
            for file in files:
                with safe_open(file, framework="pt", device="cpu") as handle:
                    for key in handle.keys():
                        self.weight_map[key] = file.name

    def keys(self) -> Iterable[str]:
        return self.weight_map.keys()

    def get(self, name: str) -> torch.Tensor:
        file_name = self.weight_map.get(name)
        if file_name is None:
            raise KeyError(f"Tensor not found: {name}")
        with safe_open(self.model_dir / file_name, framework="pt", device="cpu") as h:
            return h.get_tensor(name).float().contiguous()


def _load_config(model_dir: Path) -> dict[str, Any]:
    with (model_dir / "config.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _find_unique(keys: set[str], suffixes: Sequence[str], layer: int) -> str:
    matches = [
        key
        for key in keys
        if any(key.endswith(suffix) for suffix in suffixes)
        and (f".{layer}." in key or f".h.{layer}." in key)
    ]
    if len(matches) != 1:
        raise KeyError(
            f"Expected one tensor for layer {layer}, suffixes={suffixes}; "
            f"found {matches[:12]}"
        )
    return matches[0]


def detect_architecture(model_dir: Path, store: SafeTensorStore) -> Architecture:
    config = _load_config(model_dir)
    keys = set(store.keys())
    hidden = int(config.get("hidden_size", config.get("n_embd")))
    layers = int(config.get("num_hidden_layers", config.get("n_layer")))
    q_heads = int(config.get("num_attention_heads", config.get("n_head")))
    kv_heads = int(config.get("num_key_value_heads", q_heads))
    head_dim = int(config.get("head_dim", hidden // q_heads))

    if any(key.endswith("self_attn.v_proj.weight") for key in keys):
        adapter = "separate_qkvo"
    elif any(key.endswith("attention.query_key_value.weight") for key in keys):
        adapter = "gpt_neox_fused_qkv"
        kv_heads = q_heads
    else:
        raise NotImplementedError(
            "Pilot supports separate QKVO and GPT-NeoX/Pythia fused QKV layouts"
        )
    return Architecture(
        model_type=str(config.get("model_type", "unknown")),
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=q_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        adapter=adapter,
    )


def load_ov_factors(
    store: SafeTensorStore, architecture: Architecture, layer: int
) -> Factors:
    keys = set(store.keys())
    d = architecture.hidden_size
    hq = architecture.num_attention_heads
    hkv = architecture.num_key_value_heads
    r = architecture.head_dim
    group_size = architecture.q_per_kv

    if architecture.adapter == "separate_qkvo":
        v_name = _find_unique(keys, ["self_attn.v_proj.weight"], layer)
        o_name = _find_unique(keys, ["self_attn.o_proj.weight"], layer)
        v_weight = store.get(v_name)
        o_weight = store.get(o_name)
        if tuple(v_weight.shape) != (hkv * r, d):
            raise ValueError(f"Unexpected {v_name} shape {tuple(v_weight.shape)}")
        if tuple(o_weight.shape) != (d, hq * r):
            raise ValueError(f"Unexpected {o_name} shape {tuple(o_weight.shape)}")
        O = torch.empty((hq, d, r), dtype=torch.float32)
        V = torch.empty((hq, r, d), dtype=torch.float32)
        for q_head in range(hq):
            kv_head = q_head // group_size
            O[q_head].copy_(o_weight[:, q_head * r : (q_head + 1) * r])
            V[q_head].copy_(v_weight[kv_head * r : (kv_head + 1) * r, :])
        return Factors(O=O, V=V, group_size=group_size)

    if architecture.adapter == "gpt_neox_fused_qkv":
        qkv_name = _find_unique(keys, ["attention.query_key_value.weight"], layer)
        o_name = _find_unique(keys, ["attention.dense.weight"], layer)
        qkv = store.get(qkv_name)
        o_weight = store.get(o_name)
        if tuple(qkv.shape) != (3 * d, d) or tuple(o_weight.shape) != (d, d):
            raise ValueError("Unexpected GPT-NeoX attention tensor shapes")
        O = torch.empty((hq, d, r), dtype=torch.float32)
        V = torch.empty((hq, r, d), dtype=torch.float32)
        for head in range(hq):
            base = head * 3 * r
            V[head].copy_(qkv[base + 2 * r : base + 3 * r, :])
            O[head].copy_(o_weight[:, head * r : (head + 1) * r])
        return Factors(O=O, V=V, group_size=1)

    raise AssertionError("unreachable adapter")


def random_probe(d: int, sketch_dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((d, sketch_dim), generator=generator) / math.sqrt(sketch_dim)


def path_labels(left_heads: int, right_heads: int) -> list[str]:
    labels: list[str] = []
    for right in range(right_heads + 1):
        for left in range(left_heads + 1):
            if right == 0 and left == 0:
                labels.append("I")
            elif right == 0:
                labels.append(f"L{left}")
            elif left == 0:
                labels.append(f"R{right}")
            else:
                labels.append(f"R{right}∘L{left}")
    return labels


def build_path_features(
    left: Factors, right: Factors, probe: torch.Tensor
) -> torch.Tensor:
    h_left, d, _ = left.O.shape
    h_right = right.O.shape[0]
    s = probe.shape[1]
    left_core = torch.einsum("hrd,ds->hrs", left.V, probe)
    left_heads = torch.einsum("hdr,hrs->hds", left.O, left_core)
    left_all = torch.empty((h_left + 1, d, s), dtype=torch.float32)
    left_all[0].copy_(probe)
    left_all[1:].copy_(left_heads)
    right_core = torch.einsum("hrd,ids->hirs", right.V, left_all)
    right_heads = torch.einsum("hdr,hirs->hids", right.O, right_core)
    paths = torch.empty((h_right + 1, h_left + 1, d, s), dtype=torch.float32)
    paths[0].copy_(left_all)
    paths[1:].copy_(right_heads)
    return paths.reshape((h_right + 1) * (h_left + 1), d * s).contiguous()


def moment_matrix(features: torch.Tensor, hidden_size: int) -> np.ndarray:
    matrix = torch.mm(features, features.T) / float(hidden_size)
    return (0.5 * (matrix + matrix.T)).double().cpu().numpy()


def _apply_givens_sweep_group(
    O: torch.Tensor,
    V: torch.Tensor,
    head_slice: slice,
    generator: torch.Generator,
) -> None:
    d = O.shape[1]
    permutation = torch.randperm(d, generator=generator)
    pairs = permutation[: 2 * (d // 2)].reshape(-1, 2)
    a, b = pairs[:, 0], pairs[:, 1]
    angles = 2.0 * math.pi * torch.rand(len(pairs), generator=generator)
    c, s = torch.cos(angles), torch.sin(angles)
    sub_o = O[head_slice]
    oa, ob = sub_o[:, a, :].clone(), sub_o[:, b, :].clone()
    sub_o[:, a, :] = c[None, :, None] * oa - s[None, :, None] * ob
    sub_o[:, b, :] = s[None, :, None] * oa + c[None, :, None] * ob
    sub_v = V[head_slice]
    va, vb = sub_v[:, :, a].clone(), sub_v[:, :, b].clone()
    sub_v[:, :, a] = c[None, None, :] * va - s[None, None, :] * vb
    sub_v[:, :, b] = s[None, None, :] * va + c[None, None, :] * vb


def structured_orbit_null(
    factors: Factors, generator: torch.Generator, sweeps: int
) -> Factors:
    O, V = factors.O.clone(), factors.V.clone()
    heads = O.shape[0]
    for group_start in range(0, heads, factors.group_size):
        sl = slice(group_start, group_start + factors.group_size)
        for _ in range(sweeps):
            _apply_givens_sweep_group(O, V, sl, generator)
    return Factors(O=O, V=V, group_size=factors.group_size)


def build_null_matrices(
    left: Factors,
    right: Factors,
    probe: torch.Tensor,
    hidden_size: int,
    samples: int,
    sweeps: int,
    seed: int,
) -> list[np.ndarray]:
    matrices: list[np.ndarray] = []
    for sample in range(samples):
        generator = torch.Generator(device="cpu").manual_seed(seed + 104729 * (sample + 1))
        left_null = structured_orbit_null(left, generator, sweeps)
        right_null = structured_orbit_null(right, generator, sweeps)
        features = build_path_features(left_null, right_null, probe)
        matrices.append(moment_matrix(features, hidden_size))
        del left_null, right_null, features
        gc.collect()
    return matrices


def generalized_spectrum(
    M: np.ndarray,
    R: np.ndarray,
    support_tol: float = 1e-8,
    ridge: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    n = M.shape[0]
    diag = np.diag(R).copy()
    positive = diag[diag > 0]
    floor = float(np.median(positive)) * 1e-12 if positive.size else 1e-12
    scale = 1.0 / np.sqrt(np.maximum(diag, floor))
    D = np.diag(scale)
    Mp0, Rp0 = D @ M @ D, D @ R @ D
    Mp, Rp = 0.5 * (Mp0 + Mp0.T), 0.5 * (Rp0 + Rp0.T)
    ridge_value = ridge * max(float(np.trace(Rp)) / max(n, 1), 1.0)
    Rp += ridge_value * np.eye(n)
    r_values, r_vectors = np.linalg.eigh(Rp)
    maximum = max(float(r_values[-1]), 1e-30)
    keep = r_values > support_tol * maximum
    if not np.any(keep):
        raise RuntimeError("Reference matrix has empty numerical support")
    W = r_vectors[:, keep] / np.sqrt(r_values[keep])[None, :]
    C = W.T @ Mp @ W
    values, vectors_white = np.linalg.eigh(0.5 * (C + C.T))
    values = np.maximum(values, 0.0)
    vectors = D @ W @ vectors_white
    vectors /= np.linalg.norm(vectors, axis=0, keepdims=True).clip(min=1e-30)
    retained = r_values[keep]
    return values, vectors, {
        "reference_rank": float(keep.sum()),
        "reference_condition": float(retained.max() / retained.min()),
        "ridge": float(ridge_value),
    }


def spectrum_metrics(values: np.ndarray) -> dict[str, float]:
    clipped = np.clip(values, 1e-12, None)
    logs = np.log(clipped)
    metrics: dict[str, float] = {
        "eigenvalue_count": float(len(clipped)),
        "lambda_min": float(clipped.min()),
        "lambda_max": float(clipped.max()),
        "lambda_mean": float(clipped.mean()),
        "lambda_median": float(np.median(clipped)),
        "log_lambda_mean": float(logs.mean()),
        "log_lambda_std": float(logs.std()),
        "relational_deviation_rms": float(np.sqrt(np.mean(logs**2))),
        "relational_surplus": float(np.mean(np.maximum(-logs, 0.0))),
        "relational_amplification": float(np.mean(np.maximum(logs, 0.0))),
        "fraction_below_0_25": float(np.mean(clipped < 0.25)),
        "fraction_below_0_50": float(np.mean(clipped < 0.50)),
        "fraction_below_0_75": float(np.mean(clipped < 0.75)),
        "fraction_above_1_50": float(np.mean(clipped > 1.50)),
        "fraction_above_2_00": float(np.mean(clipped > 2.00)),
    }
    for q in (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99):
        metrics[f"lambda_q{int(q*100):02d}"] = float(np.quantile(clipped, q))
    return metrics


def calibrate_metrics(
    real_metrics: dict[str, float], null_metrics: list[dict[str, float]]
) -> dict[str, dict[str, float]]:
    calibration: dict[str, dict[str, float]] = {}
    for name, real in real_metrics.items():
        samples = np.asarray([item[name] for item in null_metrics], dtype=float)
        mean = float(samples.mean())
        std = float(samples.std(ddof=1)) if len(samples) > 1 else 0.0
        calibration[name] = {
            "real": float(real),
            "null_mean": mean,
            "null_std": std,
            "z_score": float((real - mean) / std) if std > 0 else float("nan"),
            "empirical_cdf": float((np.sum(samples <= real) + 1) / (len(samples) + 1)),
        }
    return calibration


def summarize_relations(
    values: np.ndarray,
    vectors: np.ndarray,
    labels: Sequence[str],
    count: int = 6,
    top_terms: int = 14,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for index in range(min(count, len(values))):
        vector = vectors[:, index]
        order = np.argsort(np.abs(vector))[::-1][:top_terms]
        maximum = max(float(np.max(np.abs(vector))), 1e-30)
        summaries.append({
            "index": index,
            "lambda": float(values[index]),
            "top_terms": [
                {"path": labels[int(term)], "coefficient_relative": float(vector[int(term)] / maximum)}
                for term in order
            ],
        })
    return summaries


def choose_windows(num_layers: int, count: int) -> list[int]:
    candidates = np.linspace(0, num_layers - 2, num=min(count, num_layers - 1))
    return sorted(set(int(round(value)) for value in candidates))


def run_window(
    store: SafeTensorStore,
    arch: Architecture,
    left_layer: int,
    sketch_dim: int,
    probe_seed: int,
    null_samples: int,
    givens_sweeps: int,
) -> dict[str, Any]:
    started = time.time()
    left = load_ov_factors(store, arch, left_layer)
    right = load_ov_factors(store, arch, left_layer + 1)
    probe = random_probe(arch.hidden_size, sketch_dim, probe_seed)
    labels = path_labels(left.O.shape[0], right.O.shape[0])
    M = moment_matrix(build_path_features(left, right, probe), arch.hidden_size)
    null_matrices = build_null_matrices(
        left, right, probe, arch.hidden_size, null_samples, givens_sweeps, probe_seed + 99991
    )
    R = np.mean(np.stack(null_matrices, axis=0), axis=0)
    values, vectors, diagnostics = generalized_spectrum(M, 0.5 * (R + R.T))
    real_metrics = spectrum_metrics(values)
    loo_metrics: list[dict[str, float]] = []
    for index, null_matrix in enumerate(null_matrices):
        reference = np.mean(
            np.stack([m for j, m in enumerate(null_matrices) if j != index], axis=0), axis=0
        )
        null_values, _, _ = generalized_spectrum(null_matrix, reference)
        loo_metrics.append(spectrum_metrics(null_values))
    return {
        "left_layer": left_layer,
        "right_layer": left_layer + 1,
        "probe_seed": probe_seed,
        "sketch_dim": sketch_dim,
        "path_count": len(labels),
        "reference_diagnostics": diagnostics,
        "generalized_eigenvalues": [float(value) for value in values],
        "metrics": real_metrics,
        "null_calibration": calibrate_metrics(real_metrics, loo_metrics),
        "null_leave_one_out_metrics": loo_metrics,
        "smallest_relations": summarize_relations(values, vectors, labels),
        "elapsed_seconds": time.time() - started,
    }


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    names = sorted(set().union(*(result["metrics"].keys() for result in results)))
    metrics: dict[str, dict[str, float]] = {}
    for name in names:
        values = np.asarray([result["metrics"][name] for result in results])
        metrics[name] = {
            "mean": float(values.mean()), "std": float(values.std()),
            "median": float(np.median(values)), "min": float(values.min()), "max": float(values.max()),
        }
    z_scores: dict[str, dict[str, float]] = {}
    for name in names:
        values = np.asarray([result["null_calibration"][name]["z_score"] for result in results])
        values = values[np.isfinite(values)]
        if values.size:
            z_scores[name] = {
                "mean": float(values.mean()), "median": float(np.median(values)),
                "min": float(values.min()), "max": float(values.max()),
            }
    return {"metrics": metrics, "calibrated_z_scores": z_scores}


def run_self_test() -> None:
    torch.manual_seed(17)
    d, heads, rank, sketch = 24, 4, 3, 3
    left = Factors(
        O=torch.randn(heads, d, rank) / math.sqrt(d),
        V=torch.randn(heads, rank, d) / math.sqrt(d), group_size=2,
    )
    left.V[1].copy_(left.V[0]); left.V[3].copy_(left.V[2])
    right = Factors(
        O=torch.randn(heads, d, rank) / math.sqrt(d),
        V=torch.randn(heads, rank, d) / math.sqrt(d), group_size=2,
    )
    right.V[1].copy_(right.V[0]); right.V[3].copy_(right.V[2])
    probe = random_probe(d, sketch, 123)
    features = build_path_features(left, right, probe)
    B_left = [torch.eye(d)] + [left.O[i] @ left.V[i] for i in range(heads)]
    B_right = [torch.eye(d)] + [right.O[i] @ right.V[i] for i in range(heads)]
    direct = torch.stack([
        (B_right[j] @ B_left[i] @ probe).reshape(-1)
        for j in range(heads + 1) for i in range(heads + 1)
    ])
    assert torch.allclose(features, direct, atol=3e-5, rtol=3e-5)
    assert np.linalg.eigvalsh(moment_matrix(features, d)).min() > -1e-5
    transformed = structured_orbit_null(left, torch.Generator().manual_seed(77), sweeps=5)
    for head in range(heads):
        before = torch.linalg.svdvals(left.O[head] @ left.V[head])
        after = torch.linalg.svdvals(transformed.O[head] @ transformed.V[head])
        assert torch.allclose(before, after, atol=4e-4, rtol=4e-4)
    assert torch.allclose(transformed.V[0], transformed.V[1], atol=1e-6)
    assert torch.allclose(transformed.V[2], transformed.V[3], atol=1e-6)
    print("GMR self-test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-model-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(".gmr-cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("gmr-output"))
    parser.add_argument("--windows", default="")
    parser.add_argument("--num-windows", type=int, default=3)
    parser.add_argument("--sketch-dim", type=int, default=2)
    parser.add_argument("--probe-seeds", type=int, default=2)
    parser.add_argument("--null-samples", type=int, default=8)
    parser.add_argument("--givens-sweeps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 4)))
    np.random.seed(args.seed); random.seed(args.seed)
    if args.self_test:
        run_self_test(); return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    model_dir = args.local_model_dir or Path(snapshot_download(
        repo_id=args.model_id, revision=args.revision, cache_dir=args.cache_dir,
        allow_patterns=["config.json", "model*.safetensors", "*.safetensors.index.json"],
    ))
    store = SafeTensorStore(Path(model_dir))
    architecture = detect_architecture(Path(model_dir), store)
    windows = (
        sorted(set(int(item) for item in args.windows.split(",")))
        if args.windows.strip() else choose_windows(architecture.num_hidden_layers, args.num_windows)
    )
    metadata = {
        "system": "GMR-v0.2 typed adjacent-layer OV path geometry",
        "model_id": args.model_id, "revision": args.revision,
        "architecture": asdict(architecture), "windows": windows,
        "sketch_dim": args.sketch_dim, "probe_seeds": args.probe_seeds,
        "null_samples": args.null_samples, "givens_sweeps": args.givens_sweeps,
        "seed": args.seed, "torch_version": torch.__version__,
        "python_version": sys.version, "platform": platform.platform(),
        "scope_note": (
            "Pilot analyzes only the linear OV value channel, ignores biases, and uses "
            "structured Givens nulls rather than exact Haar draws. Outputs are structural measurements."
        ),
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    results: list[dict[str, Any]] = []
    for window_index, left_layer in enumerate(windows):
        for probe_index in range(args.probe_seeds):
            probe_seed = args.seed + 1_000_003 * probe_index + 10_007 * left_layer
            print(f"[{window_index+1}/{len(windows)}] layers {left_layer}->{left_layer+1}, probe {probe_index+1}/{args.probe_seeds}", flush=True)
            result = run_window(
                store, architecture, left_layer, args.sketch_dim, probe_seed,
                args.null_samples, args.givens_sweeps,
            )
            results.append(result)
            stem = f"layers_{left_layer:02d}_{left_layer+1:02d}_probe_{probe_index:02d}.json"
            (args.output_dir / stem).write_text(json.dumps(result, indent=2), encoding="utf-8")
            z = result["null_calibration"]["relational_deviation_rms"]["z_score"]
            print(f"  median lambda={result['metrics']['lambda_median']:.4g}; RMS(log lambda)={result['metrics']['relational_deviation_rms']:.4g}; null-z={z:.3g}; elapsed={result['elapsed_seconds']:.1f}s", flush=True)
    summary = {
        "model_id": args.model_id, "architecture": asdict(architecture),
        "windows": windows, "aggregate": aggregate(results),
        "total_elapsed_seconds": time.time() - started,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows: list[dict[str, Any]] = []
    for result in results:
        row: dict[str, Any] = {
            "model_id": args.model_id, "left_layer": result["left_layer"],
            "right_layer": result["right_layer"], "probe_seed": result["probe_seed"],
            "elapsed_seconds": result["elapsed_seconds"],
        }
        row.update(result["metrics"])
        for name, values in result["null_calibration"].items():
            row[f"z_{name}"] = values["z_score"]
            row[f"cdf_{name}"] = values["empirical_cdf"]
        rows.append(row)
    if rows:
        with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
