"""Command-line runner for the first cross-architecture GMR pilot."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from .adapters import BaseOVAdapter, create_adapter
from .core import (
    average_grams,
    build_adjacent_path_sketch,
    generalized_spectrum,
    gram_from_actions,
    make_probe,
    orbit_conjugate_layer,
    summarize_spectrum,
    top_relation_terms,
)


def stable_seed(*parts: object) -> int:
    payload = "::".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def sanitise_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", value).strip("_")


def parse_windows(spec: str, num_layers: int) -> list[int]:
    """Parse explicit starts or choose evenly spaced adjacent-layer windows."""

    if num_layers < 2:
        raise ValueError("A model needs at least two layers for adjacent paths")
    max_start = num_layers - 2
    spec = spec.strip()
    if spec.isdigit():
        count = max(1, int(spec))
        count = min(count, max_start + 1)
        if count == 1:
            return [max_start // 2]
        points = torch.linspace(0, max_start, steps=count)
        return sorted(set(int(round(x.item())) for x in points))

    starts = sorted(set(int(item.strip()) for item in spec.split(",") if item.strip()))
    if not starts:
        raise ValueError("No windows selected")
    if starts[0] < 0 or starts[-1] > max_start:
        raise ValueError(f"Window starts must lie in [0, {max_start}]")
    return starts


def download_snapshot(
    repo_id: str,
    revision: str,
    destination: Path,
) -> Path:
    """Download only config and safetensor files from Hugging Face."""

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - exercised in CI only
        raise RuntimeError(
            "huggingface_hub is required when --local-model-dir is not supplied"
        ) from exc

    destination.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=destination,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "model-*.safetensors",
        ],
    )
    return Path(path)


def numeric_mapping(data: Any) -> dict[str, float]:
    if dataclasses.is_dataclass(data):
        source = dataclasses.asdict(data)
    elif isinstance(data, dict):
        source = data
    else:
        raise TypeError(type(data))
    result: dict[str, float] = {}
    for key, value in source.items():
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            result[str(key)] = float(value)
    return result


def calibration_zscores(
    real_summary: dict[str, float],
    null_summaries: Sequence[dict[str, float]],
) -> dict[str, float | None]:
    output: dict[str, float | None] = {}
    if len(null_summaries) < 2:
        return {key: None for key in real_summary}
    for key, real_value in real_summary.items():
        values = [item[key] for item in null_summaries if key in item]
        if len(values) < 2:
            output[key] = None
            continue
        mean = statistics.fmean(values)
        std = statistics.pstdev(values)
        output[key] = None if std <= 1e-12 else (real_value - mean) / std
    return output


def analyse_window(
    *,
    adapter: BaseOVAdapter,
    layer: int,
    model_key: str,
    sketch_dim: int,
    null_draws: int,
    reflections: int,
    include_residual: bool,
    support_tol: float,
    regularization: float,
    top_relations: int,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Compute real/null relative path geometry for one adjacent-layer window."""

    start_time = time.time()
    first = adapter.load_layer(layer)
    second = adapter.load_layer(layer + 1)
    geometry = adapter.geometry
    share_groups = geometry.num_key_value_heads < geometry.num_attention_heads

    probe_seed = stable_seed(model_key, layer, "probe")
    probe = make_probe(
        geometry.hidden_size,
        sketch_dim,
        seed=probe_seed,
        dtype=torch.float32,
    )

    real_sketch = build_adjacent_path_sketch(
        first, second, probe, include_residual=include_residual
    )
    real_gram = gram_from_actions(real_sketch.actions).to(dtype=torch.float64)
    del real_sketch.actions

    null_grams: list[torch.Tensor] = []
    for draw in range(null_draws):
        draw_seed = stable_seed(model_key, layer, "null", draw)
        first_null = orbit_conjugate_layer(
            first,
            seed=draw_seed,
            n_reflections=reflections,
            share_by_group=share_groups,
        )
        second_null = orbit_conjugate_layer(
            second,
            seed=draw_seed + 97_409,
            n_reflections=reflections,
            share_by_group=share_groups,
        )
        null_sketch = build_adjacent_path_sketch(
            first_null,
            second_null,
            probe,
            include_residual=include_residual,
        )
        null_grams.append(gram_from_actions(null_sketch.actions).to(dtype=torch.float64))
        del first_null, second_null, null_sketch
        gc.collect()

    reference = average_grams(null_grams)
    spectrum = generalized_spectrum(
        real_gram,
        reference,
        support_tol=support_tol,
        regularization=regularization,
    )
    summary_obj = summarize_spectrum(spectrum.eigenvalues)
    summary = numeric_mapping(summary_obj)

    null_summaries: list[dict[str, float]] = []
    if len(null_grams) >= 3:
        null_total = sum(null_grams[1:], null_grams[0].clone())
        for index, null_gram in enumerate(null_grams):
            reference_minus = (null_total - null_gram) / float(len(null_grams) - 1)
            null_spectrum = generalized_spectrum(
                null_gram,
                reference_minus,
                support_tol=support_tol,
                regularization=regularization,
            )
            null_summaries.append(
                numeric_mapping(summarize_spectrum(null_spectrum.eigenvalues))
            )

    zscores = calibration_zscores(summary, null_summaries)

    relation_entries: list[dict[str, Any]] = []
    n_relations = min(top_relations, spectrum.eigenvalues.numel())
    for relation_index in range(n_relations):
        vector = spectrum.relation_vectors[:, relation_index]
        relation_entries.append(
            {
                "rank": relation_index,
                "lambda": float(spectrum.eigenvalues[relation_index].item()),
                "terms": [
                    {"path": label, "coefficient": coefficient}
                    for label, coefficient in top_relation_terms(
                        vector, real_sketch.labels, top_k=12
                    )
                ],
            }
        )

    null_metric_stats: dict[str, dict[str, float]] = {}
    if null_summaries:
        for key in null_summaries[0]:
            values = [item[key] for item in null_summaries]
            null_metric_stats[key] = {
                "mean": statistics.fmean(values),
                "std": statistics.pstdev(values),
                "min": min(values),
                "max": max(values),
            }

    record: dict[str, Any] = {
        "layer_start": layer,
        "layer_end": layer + 1,
        "depth": layer / max(1, geometry.num_layers - 2),
        "n_paths": len(real_sketch.labels),
        "sketch_dim": sketch_dim,
        "null_draws": null_draws,
        "householder_reflections": reflections,
        "null_group_policy": "shared-kv-group" if share_groups else "independent-head",
        "include_residual": include_residual,
        "null_support_rank": spectrum.null_support_rank,
        "null_threshold": spectrum.null_threshold,
        "ridge": spectrum.regularization,
        "metrics": summary,
        "metric_zscores": zscores,
        "null_metric_stats": null_metric_stats,
        "smallest_relations": relation_entries,
        "elapsed_seconds": time.time() - start_time,
    }

    tensors = {
        "real_gram": real_gram.cpu(),
        "null_reference": reference.cpu(),
        "eigenvalues": spectrum.eigenvalues.cpu(),
        "relation_vectors": spectrum.relation_vectors[:, :n_relations].cpu(),
    }
    return record, tensors


def aggregate_windows(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate window summaries without collapsing the full layer profile."""

    if not records:
        raise ValueError("No window records")

    metric_keys = sorted(records[0]["metrics"])
    z_keys = sorted(records[0]["metric_zscores"])
    aggregate: dict[str, Any] = {
        "n_windows": len(records),
        "layer_starts": [record["layer_start"] for record in records],
        "metrics": {},
        "metric_zscores": {},
    }

    depths = torch.tensor([record["depth"] for record in records], dtype=torch.float64)

    for key in metric_keys:
        values = torch.tensor(
            [record["metrics"][key] for record in records], dtype=torch.float64
        )
        aggregate["metrics"][key] = _profile_stats(values, depths)

    for key in z_keys:
        pairs = [
            (record["depth"], record["metric_zscores"][key])
            for record in records
            if record["metric_zscores"][key] is not None
        ]
        if not pairs:
            continue
        local_depths = torch.tensor([pair[0] for pair in pairs], dtype=torch.float64)
        values = torch.tensor([pair[1] for pair in pairs], dtype=torch.float64)
        aggregate["metric_zscores"][key] = _profile_stats(values, local_depths)

    return aggregate


def _profile_stats(values: torch.Tensor, depths: torch.Tensor) -> dict[str, float]:
    stats = {
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "early": float(values[0].item()),
        "late": float(values[-1].item()),
    }
    if values.numel() >= 2 and float(depths.std(unbiased=False).item()) > 0.0:
        x = depths - depths.mean()
        y = values - values.mean()
        slope = (x @ y) / (x @ x)
        corr_denom = torch.sqrt((x @ x) * (y @ y))
        corr = torch.tensor(0.0, dtype=torch.float64)
        if float(corr_denom.item()) > 0.0:
            corr = (x @ y) / corr_denom
        stats["depth_slope"] = float(slope.item())
        stats["depth_correlation"] = float(corr.item())
    else:
        stats["depth_slope"] = 0.0
        stats["depth_correlation"] = 0.0
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face repository ID")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-model-dir", type=Path)
    parser.add_argument("--cache-root", type=Path, default=Path(".gmr-cache"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--windows",
        default="5",
        help="Number of evenly spaced windows or comma-separated layer starts",
    )
    parser.add_argument("--sketch-dim", type=int, default=32)
    parser.add_argument("--null-draws", type=int, default=6)
    parser.add_argument("--reflections", type=int, default=12)
    parser.add_argument("--include-residual", action="store_true")
    parser.add_argument("--support-tol", type=float, default=1e-7)
    parser.add_argument("--regularization", type=float, default=1e-6)
    parser.add_argument("--top-relations", type=int, default=4)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.null_draws < 2:
        raise ValueError("At least two null draws are required")
    if args.sketch_dim <= 0 or args.reflections < 0:
        raise ValueError("Invalid sketch/reflection settings")

    torch.set_num_threads(max(1, args.threads))
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)

    model_key = f"{args.model}@{args.revision}"
    if args.local_model_dir is None:
        local_name = sanitise_name(model_key)
        model_dir = download_snapshot(
            args.model,
            args.revision,
            args.cache_root / local_name,
        )
    else:
        model_dir = args.local_model_dir

    adapter = create_adapter(model_dir)
    geometry = adapter.geometry
    windows = parse_windows(args.windows, geometry.num_layers)

    metadata = {
        "system": "GMR-v0.2-typed-adjacent-OV",
        "model": args.model,
        "revision": args.revision,
        "model_dir": str(model_dir),
        "geometry": dataclasses.asdict(geometry),
        "settings": {
            "windows": windows,
            "sketch_dim": args.sketch_dim,
            "null_draws": args.null_draws,
            "householder_reflections": args.reflections,
            "include_residual": args.include_residual,
            "support_tol": args.support_tol,
            "regularization": args.regularization,
            "threads": args.threads,
        },
        "epistemic_note": (
            "The orbit null uses a finite product of Householder reflections, "
            "not an exact Haar integral. GQA runs conservatively share one "
            "conjugation across query heads attached to the same KV head."
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )

    records: list[dict[str, Any]] = []
    tensor_payload: dict[str, Any] = {}
    for layer in windows:
        print(f"[GMR] {model_key}: window {layer}->{layer + 1}", flush=True)
        record, tensors = analyse_window(
            adapter=adapter,
            layer=layer,
            model_key=model_key,
            sketch_dim=args.sketch_dim,
            null_draws=args.null_draws,
            reflections=args.reflections,
            include_residual=args.include_residual,
            support_tol=args.support_tol,
            regularization=args.regularization,
            top_relations=args.top_relations,
        )
        records.append(record)
        tensor_payload[f"window_{layer}"] = tensors
        print(
            "[GMR] "
            f"lambda_min={record['metrics']['min_lambda']:.5g} "
            f"lower_log_mass={record['metrics']['lower_log_mass']:.5g} "
            f"elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )
        gc.collect()

    with (args.output / "windows.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    aggregate = aggregate_windows(records)
    summary = {**metadata, "aggregate": aggregate, "windows_data": records}
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    torch.save(tensor_payload, args.output / "matrices.pt")

    print(json.dumps(aggregate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
