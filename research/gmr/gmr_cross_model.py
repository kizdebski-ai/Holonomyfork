#!/usr/bin/env python3
"""Cross-model GMR-v0.2 structural survey.

The survey uses the architecture-preserving factor null as its primary
reference. It supports common Llama/Qwen/OPT/GPT-Neo layouts plus GPT-NeoX,
BLOOM and GPT-2 fused QKV layouts. Only checkpoint weights are used.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open

import gmr_pilot as gmr
from gmr_robust import build_reference


class FlexibleStore:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.weight_map: dict[str, str] = {}
        self.kind: dict[str, str] = {}
        self._bin_cache_name: str | None = None
        self._bin_cache: dict[str, torch.Tensor] | None = None

        st_indexes = sorted(model_dir.glob("*.safetensors.index.json"))
        bin_indexes = sorted(model_dir.glob("*.bin.index.json"))
        if st_indexes:
            with st_indexes[0].open("r", encoding="utf-8") as f:
                for key, file in json.load(f)["weight_map"].items():
                    self.weight_map[key] = file
                    self.kind[key] = "safetensors"
        elif sorted(model_dir.glob("*.safetensors")):
            for file in sorted(model_dir.glob("*.safetensors")):
                with safe_open(file, framework="pt", device="cpu") as handle:
                    for key in handle.keys():
                        self.weight_map[key] = file.name
                        self.kind[key] = "safetensors"
        elif bin_indexes:
            with bin_indexes[0].open("r", encoding="utf-8") as f:
                for key, file in json.load(f)["weight_map"].items():
                    self.weight_map[key] = file
                    self.kind[key] = "bin"
        else:
            bins = sorted(model_dir.glob("pytorch_model*.bin"))
            if not bins:
                raise FileNotFoundError(f"No supported checkpoint files in {model_dir}")
            state = torch.load(bins[0], map_location="cpu", weights_only=True)
            for key in state:
                self.weight_map[key] = bins[0].name
                self.kind[key] = "bin"
            self._bin_cache_name = bins[0].name
            self._bin_cache = state

    def keys(self) -> Iterable[str]:
        return self.weight_map.keys()

    def get(self, name: str) -> torch.Tensor:
        file = self.weight_map[name]
        if self.kind[name] == "safetensors":
            with safe_open(self.model_dir / file, framework="pt", device="cpu") as h:
                return h.get_tensor(name).float().contiguous()
        if self._bin_cache_name != file:
            self._bin_cache = torch.load(
                self.model_dir / file, map_location="cpu", weights_only=True
            )
            self._bin_cache_name = file
        assert self._bin_cache is not None
        return self._bin_cache[name].float().contiguous()


def first(config: dict[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in config and config[name] is not None:
            return config[name]
    if default is not None:
        return default
    raise KeyError(names)


def load_architecture(model_dir: Path) -> tuple[gmr.Architecture, dict[str, Any]]:
    with (model_dir / "config.json").open("r", encoding="utf-8") as f:
        c = json.load(f)
    d = int(first(c, "hidden_size", "n_embd", "d_model"))
    hq = int(first(c, "num_attention_heads", "num_heads", "n_head"))
    hkv = int(c.get("num_key_value_heads", c.get("num_kv_heads", hq)))
    layers = int(first(c, "num_hidden_layers", "num_layers", "n_layer"))
    r = int(c.get("head_dim", d // hq))
    return (
        gmr.Architecture(
            model_type=str(c.get("model_type", "unknown")),
            hidden_size=d,
            num_hidden_layers=layers,
            num_attention_heads=hq,
            num_key_value_heads=hkv,
            head_dim=r,
        ),
        c,
    )


def orient_v(weight: torch.Tensor, rows: int, d: int) -> torch.Tensor:
    if tuple(weight.shape) == (rows, d):
        return weight
    if tuple(weight.shape) == (d, rows):
        return weight.T.contiguous()
    raise ValueError(f"Cannot orient V matrix {tuple(weight.shape)} as {(rows,d)}")


def orient_o(weight: torch.Tensor, d: int, cols: int) -> torch.Tensor:
    if tuple(weight.shape) == (d, cols):
        return weight
    if tuple(weight.shape) == (cols, d):
        return weight.T.contiguous()
    raise ValueError(f"Cannot orient O matrix {tuple(weight.shape)} as {(d,cols)}")


def split_separate(
    store: FlexibleStore,
    architecture: gmr.Architecture,
    v_name: str,
    o_name: str,
) -> gmr.Factors:
    d, hq, hkv, r, group = (
        architecture.hidden_size,
        architecture.num_attention_heads,
        architecture.num_key_value_heads,
        architecture.head_dim,
        architecture.q_per_kv,
    )
    vw = orient_v(store.get(v_name), hkv * r, d)
    ow = orient_o(store.get(o_name), d, hq * r)
    V = torch.empty((hq, r, d), dtype=torch.float32)
    O = torch.empty((hq, d, r), dtype=torch.float32)
    for qh in range(hq):
        kvh = qh // group
        V[qh].copy_(vw[kvh*r:(kvh+1)*r, :])
        O[qh].copy_(ow[:, qh*r:(qh+1)*r])
    return gmr.Factors(O=O, V=V)


def split_neox_interleaved(
    store: FlexibleStore,
    architecture: gmr.Architecture,
    qkv_name: str,
    o_name: str,
) -> gmr.Factors:
    d, h, r = (
        architecture.hidden_size,
        architecture.num_attention_heads,
        architecture.head_dim,
    )
    qkv = store.get(qkv_name)
    if tuple(qkv.shape) == (d, 3*d):
        qkv = qkv.T.contiguous()
    if tuple(qkv.shape) != (3*d, d):
        raise ValueError(f"Unexpected fused QKV shape {tuple(qkv.shape)}")
    blocks = qkv.reshape(h, 3*r, d)
    V = blocks[:, 2*r:3*r, :].contiguous()
    ow = orient_o(store.get(o_name), d, h*r)
    O = torch.stack([ow[:, i*r:(i+1)*r] for i in range(h)])
    return gmr.Factors(O=O, V=V)


def split_gpt2_conv1d(
    store: FlexibleStore,
    architecture: gmr.Architecture,
    qkv_name: str,
    o_name: str,
) -> gmr.Factors:
    d, h, r = (
        architecture.hidden_size,
        architecture.num_attention_heads,
        architecture.head_dim,
    )
    qkv = store.get(qkv_name)
    if tuple(qkv.shape) == (3*d, d):
        qkv = qkv.T.contiguous()
    if tuple(qkv.shape) != (d, 3*d):
        raise ValueError(f"Unexpected GPT-2 c_attn shape {tuple(qkv.shape)}")
    v_full = qkv[:, 2*d:3*d].T.contiguous()
    V = v_full.reshape(h, r, d).contiguous()
    proj = store.get(o_name)
    if tuple(proj.shape) != (d, d):
        raise ValueError(f"Unexpected GPT-2 c_proj shape {tuple(proj.shape)}")
    o_full = proj.T.contiguous()
    O = torch.stack([o_full[:, i*r:(i+1)*r] for i in range(h)])
    return gmr.Factors(O=O, V=V)


def resolve_and_load(
    store: FlexibleStore, architecture: gmr.Architecture, layer: int
) -> tuple[gmr.Factors, str]:
    keys = set(store.keys())
    separate = [
        (f"model.layers.{layer}.self_attn.v_proj.weight",
         f"model.layers.{layer}.self_attn.o_proj.weight"),
        (f"model.layers.{layer}.self_attn.v_proj.weight",
         f"model.layers.{layer}.self_attn.out_proj.weight"),
        (f"model.decoder.layers.{layer}.self_attn.v_proj.weight",
         f"model.decoder.layers.{layer}.self_attn.out_proj.weight"),
        (f"transformer.h.{layer}.attn.attention.v_proj.weight",
         f"transformer.h.{layer}.attn.attention.out_proj.weight"),
        (f"transformer.h.{layer}.attn.v_proj.weight",
         f"transformer.h.{layer}.attn.out_proj.weight"),
        (f"transformer.h.{layer}.self_attention.v_proj.weight",
         f"transformer.h.{layer}.self_attention.dense.weight"),
    ]
    for v_name, o_name in separate:
        if v_name in keys and o_name in keys:
            return split_separate(store, architecture, v_name, o_name), "separate_v_o"

    fused = [
        (f"gpt_neox.layers.{layer}.attention.query_key_value.weight",
         f"gpt_neox.layers.{layer}.attention.dense.weight"),
        (f"transformer.h.{layer}.self_attention.query_key_value.weight",
         f"transformer.h.{layer}.self_attention.dense.weight"),
    ]
    for qkv_name, o_name in fused:
        if qkv_name in keys and o_name in keys:
            return split_neox_interleaved(
                store, architecture, qkv_name, o_name
            ), "fused_interleaved_qkv"

    gpt2 = (
        f"transformer.h.{layer}.attn.c_attn.weight",
        f"transformer.h.{layer}.attn.c_proj.weight",
    )
    if gpt2[0] in keys and gpt2[1] in keys:
        return split_gpt2_conv1d(
            store, architecture, gpt2[0], gpt2[1]
        ), "gpt2_conv1d"

    vm = sorted(k for k in keys if f".{layer}." in k and k.endswith("v_proj.weight"))
    om = sorted(
        k for k in keys
        if f".{layer}." in k and k.endswith(("o_proj.weight", "out_proj.weight"))
    )
    if len(vm) == len(om) == 1:
        return split_separate(store, architecture, vm[0], om[0]), "suffix_fallback"
    relevant = sorted(k for k in keys if f".{layer}." in k and any(
        term in k.lower() for term in ("attn", "attention", "query_key", "qkv")
    ))
    raise KeyError(f"Unsupported layer {layer}; candidates={relevant[:40]}")


def profile_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    ordered = sorted(rows, key=lambda row: row["normalized_depth"])
    x = np.asarray([row["normalized_depth"] for row in ordered])
    y = np.asarray([row["relational_deviation_rms"] for row in ordered])
    q05 = np.asarray([row["lambda_q05"] for row in ordered])
    if len(x) > 1:
        auc = float(np.trapezoid(y, x))
    else:
        auc = float(y[0])
    peak = int(np.argmax(y))
    return {
        "gmr_rms_mean": float(y.mean()),
        "gmr_rms_std_depth": float(y.std()),
        "gmr_rms_max": float(y.max()),
        "gmr_rms_auc_depth": auc,
        "gmr_peak_depth": float(x[peak]),
        "gmr_q05_mean": float(q05.mean()),
        "gmr_q05_min": float(q05.min()),
        "gmr_lambda_median_mean": float(np.mean([row["lambda_median"] for row in ordered])),
        "gmr_log_lambda_std_mean": float(np.mean([row["log_lambda_std"] for row in ordered])),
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
    parser.add_argument("--null-samples", type=int, default=8)
    parser.add_argument("--reflections", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260812)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model_dir = Path(snapshot_download(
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
    ))
    architecture, raw_config = load_architecture(model_dir)
    store = FlexibleStore(model_dir)
    selected = gmr.windows(architecture.num_hidden_layers, args.num_windows)
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    layout_kinds: set[str] = set()

    for left_layer in selected:
        print(f"{args.model_id}: {left_layer}->{left_layer+1}", flush=True)
        left, left_kind = resolve_and_load(store, architecture, left_layer)
        right, right_kind = resolve_and_load(store, architecture, left_layer + 1)
        layout_kinds.update((left_kind, right_kind))
        matrices: list[np.ndarray] = []
        references: list[np.ndarray] = []
        probe_metrics: list[dict[str, Any]] = []
        for probe_index in range(args.probe_seeds):
            probe_seed = args.seed + 1_000_003 * probe_index + 10_007 * left_layer
            probe = gmr.random_probe(
                architecture.hidden_size, args.probe_dim, probe_seed
            )
            M = gmr.moment(
                gmr.path_features(left, right, probe), architecture.hidden_size
            )
            R = build_reference(
                left=left,
                right=right,
                architecture=architecture,
                probe=probe,
                samples=args.null_samples,
                reflections=args.reflections,
                seed=probe_seed + 99_991,
                mode="gqa_factor",
            )
            lam, _, diagnostics = gmr.generalized(M, R)
            probe_metrics.append({
                "probe_seed": probe_seed,
                "metrics": gmr.metrics(lam),
                "diagnostics": diagnostics,
            })
            matrices.append(M)
            references.append(R)
            del probe, M, R, lam
            gc.collect()

        M_bar = np.mean(np.stack(matrices), axis=0)
        R_bar = np.mean(np.stack(references), axis=0)
        lam, vec, diagnostics = gmr.generalized(M_bar, R_bar)
        met = gmr.metrics(lam)
        normalized_depth = left_layer / max(1, architecture.num_hidden_layers - 2)
        row = {
            "model_id": args.model_id,
            "left_layer": left_layer,
            "right_layer": left_layer + 1,
            "normalized_depth": normalized_depth,
            "path_count": int((architecture.num_attention_heads + 1) ** 2),
            **diagnostics,
            **met,
        }
        rows.append(row)
        details.append({
            **row,
            "probe_runs": probe_metrics,
            "smallest_relations": gmr.relation_summary(
                lam, vec, gmr.labels(architecture.num_attention_heads)
            ),
        })
        np.savez_compressed(
            args.output / f"window_{left_layer:03d}_{left_layer+1:03d}.npz",
            generalized_eigenvalues=lam,
            generalized_eigenvectors=vec[:, : min(32, vec.shape[1])],
        )
        del left, right, matrices, references, M_bar, R_bar, lam, vec
        gc.collect()

    try:
        info = HfApi().model_info(args.model_id)
        parameter_count = int(info.safetensors.total) if info.safetensors else None
        created_at = info.created_at.isoformat() if info.created_at else None
    except Exception:
        parameter_count, created_at = None, None

    summary = {
        "system": "GMR-v0.2 cross-model survey; GQA-factor null",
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
            "null_samples": args.null_samples,
            "reflections": args.reflections,
            "seed": args.seed,
        },
        "profile": profile_summary(rows),
        "windows": rows,
        "runtime_seconds": time.time() - started,
        "notes": [
            "The GQA-factor null preserves shared V factors and local singular spectra.",
            "Finite Householder products approximate orthogonal randomization.",
            "OV paths omit input-dependent QK attention patterns.",
        ],
    }
    with (args.output / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (args.output / "details.json").open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
