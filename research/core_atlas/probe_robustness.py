#!/usr/bin/env python3
"""Robustness audit for the Qwen3-14B Core Atlas propagated probe.

The original atlas intentionally preserved a globally propagated semantic-free
state. This audit repeats that instrument across independent isotropic seeds
and computes exact per-SwiGLU-channel contribution envelopes at selected
layers. It separates probe instability from checkpoint structure.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from research.core_atlas.core_atlas import (
    SafeTensorStore,
    load_layer,
    qwen3_block_forward,
    read_architecture,
)


def isotropic_batch(batch: int, sequence: int, hidden: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((batch, sequence, hidden), generator=generator)
    return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True)).clamp_min(1e-12)


def rms_per_batch(x: torch.Tensor) -> np.ndarray:
    return torch.sqrt(x.float().pow(2).mean(dim=(1, 2))).cpu().numpy()


def channel_contribution_envelope(
    mlp_input: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-atom output-norm envelope before cancellation between atoms."""
    gate = F.linear(mlp_input.float(), gate_proj.float())
    up = F.linear(mlp_input.float(), up_proj.float())
    hidden = F.silu(gate) * up
    hidden_l2 = torch.sqrt(hidden.pow(2).sum(dim=1))
    down_norm = torch.linalg.vector_norm(down_proj.float(), dim=0)
    envelope = hidden_l2 * down_norm[None, :]
    activation_rms = torch.sqrt(hidden.pow(2).mean(dim=1))
    return envelope.cpu().numpy(), activation_rms.cpu().numpy()


def static_atom_amplitude(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> np.ndarray:
    return (
        torch.linalg.vector_norm(gate.float(), dim=1)
        * torch.linalg.vector_norm(up.float(), dim=1)
        * torch.linalg.vector_norm(down.float(), dim=0)
    ).cpu().numpy()


def top_records(values: np.ndarray, count: int = 16) -> list[dict[str, float | int]]:
    order = np.argsort(values)[::-1][:count]
    return [
        {"channel": int(index), "value": float(values[index]), "rank": int(rank + 1)}
        for rank, index in enumerate(order)
    ]


def save_figures(rows: list[dict[str, Any]], selected: dict[str, Any], out: Path) -> None:
    import matplotlib.pyplot as plt

    frame: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        frame.setdefault(int(row["seed_index"]), []).append(row)
    fig, ax = plt.subplots(figsize=(12, 7))
    for seed, items in sorted(frame.items()):
        items = sorted(items, key=lambda item: item["layer"])
        ax.plot(
            [item["layer"] for item in items],
            [item["post_rms"] for item in items],
            label=f"seed {seed}",
        )
    ax.set_xlabel("Layer")
    ax.set_ylabel("Propagated-state RMS")
    ax.set_title("Probe robustness: propagated isotropic states through Qwen3-14B-Base")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "propagated_rms_by_seed.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    layers = sorted(int(key) for key in selected)
    seeds = len(next(iter(selected.values()))["propagated"])
    matrix = np.zeros((len(layers), seeds), dtype=float)
    for i, layer in enumerate(layers):
        for j, record in enumerate(selected[str(layer)]["propagated"]):
            matrix[i, j] = record["top_share"]
    fig, ax = plt.subplots(figsize=(10, 5))
    image = ax.imshow(matrix, aspect="auto")
    ax.set_yticks(range(len(layers)), labels=[str(layer) for layer in layers])
    ax.set_xticks(range(seeds), labels=[str(seed) for seed in range(seeds)])
    ax.set_xlabel("Probe seed index")
    ax.set_ylabel("Layer")
    ax.set_title("Share of per-atom envelope carried by the strongest SwiGLU channel")
    fig.colorbar(image, ax=ax, label="Top-channel share")
    fig.tight_layout()
    fig.savefig(out / "selected_layer_top_channel_share.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-14B-Base")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache-hf"))
    parser.add_argument("--output-dir", type=Path, default=Path("probe-robustness"))
    parser.add_argument("--batch-seeds", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=4)
    parser.add_argument("--selected-layers", default="5,6,7,18,19,20,37,38,39")
    parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 4)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    selected_layers = sorted({int(item) for item in args.selected_layers.split(",") if item})

    model_dir = Path(
        snapshot_download(
            repo_id=args.model_id,
            revision=args.revision,
            cache_dir=args.cache_dir,
            allow_patterns=["config.json", "model*.safetensors", "*.safetensors.index.json"],
        )
    )
    arch = read_architecture(model_dir)
    store = SafeTensorStore(model_dir)
    state = isotropic_batch(args.batch_seeds, args.sequence_length, arch.hidden_size, args.seed)

    rows: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}
    for layer in range(arch.num_hidden_layers):
        weights = load_layer(store, layer)
        before = state
        response = qwen3_block_forward(before, weights, arch)
        after = response["block_output"].float()
        attention = response["attention_output"].float()
        mlp = response["mlp_output"].float()
        entropy = response["attention_entropy"].mean(dim=(1, 2)).cpu().numpy()
        before_rms = rms_per_batch(before)
        after_rms = rms_per_batch(after)
        attn_rms = rms_per_batch(attention)
        mlp_rms = rms_per_batch(mlp)
        delta_rms = rms_per_batch(after - before)
        for seed_index in range(args.batch_seeds):
            rows.append(
                {
                    "layer": layer,
                    "seed_index": seed_index,
                    "pre_rms": float(before_rms[seed_index]),
                    "post_rms": float(after_rms[seed_index]),
                    "rms_ratio": float(after_rms[seed_index] / max(before_rms[seed_index], 1e-30)),
                    "attention_rms": float(attn_rms[seed_index]),
                    "mlp_rms": float(mlp_rms[seed_index]),
                    "block_delta_rms": float(delta_rms[seed_index]),
                    "attention_entropy": float(entropy[seed_index]),
                }
            )

        if layer in selected_layers:
            envelope, activation = channel_contribution_envelope(
                response["mlp_input"], weights.gate_proj, weights.up_proj, weights.down_proj
            )
            local_input = isotropic_batch(
                args.batch_seeds,
                args.sequence_length,
                arch.hidden_size,
                args.seed + 100_003 + layer,
            )
            local_response = qwen3_block_forward(local_input, weights, arch)
            local_envelope, local_activation = channel_contribution_envelope(
                local_response["mlp_input"],
                weights.gate_proj,
                weights.up_proj,
                weights.down_proj,
            )
            static = static_atom_amplitude(weights.gate_proj, weights.up_proj, weights.down_proj)
            entry: dict[str, Any] = {
                "static_top": top_records(static),
                "propagated": [],
                "local": [],
            }
            for seed_index in range(args.batch_seeds):
                for matrix, act, target in (
                    (envelope, activation, entry["propagated"]),
                    (local_envelope, local_activation, entry["local"]),
                ):
                    vector = matrix[seed_index]
                    order = np.argsort(vector)[::-1]
                    total = float(vector.sum())
                    target.append(
                        {
                            "seed_index": seed_index,
                            "top_channel": int(order[0]),
                            "top_value": float(vector[order[0]]),
                            "top_share": float(vector[order[0]] / max(total, 1e-30)),
                            "effective_channels": float(
                                total**2 / max(float(np.sum(vector**2)), 1e-30)
                            ),
                            "top": top_records(vector),
                            "activation_top": top_records(act[seed_index]),
                        }
                    )
            selected[str(layer)] = entry

        state = after.detach()
        del weights, response, attention, mlp
        gc.collect()

    with (args.output_dir / "propagation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "selected_layers.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )

    frame: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        frame.setdefault(int(row["seed_index"]), []).append(row)
    transitions = []
    for seed_index, items in sorted(frame.items()):
        items = sorted(items, key=lambda item: item["layer"])
        ratios = np.asarray([item["rms_ratio"] for item in items])
        order = np.argsort(ratios)[::-1][:8]
        transitions.append(
            {
                "seed_index": seed_index,
                "final_rms": float(items[-1]["post_rms"]),
                "top_rms_ratios": [
                    {"layer": int(items[index]["layer"]), "ratio": float(ratios[index])}
                    for index in order
                ],
            }
        )
    summary = {
        "model_id": args.model_id,
        "architecture": {
            "hidden_size": arch.hidden_size,
            "intermediate_size": arch.intermediate_size,
            "layers": arch.num_hidden_layers,
            "q_heads": arch.num_attention_heads,
            "kv_heads": arch.num_key_value_heads,
        },
        "batch_seeds": args.batch_seeds,
        "sequence_length": args.sequence_length,
        "selected_layers": selected_layers,
        "transitions": transitions,
        "interpretation_guardrail": (
            "The propagated instrument samples off-manifold residual states. Seed-stable jumps are "
            "properties of the model-plus-probe instrument, not automatically natural-language behavior."
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_figures(rows, selected, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
