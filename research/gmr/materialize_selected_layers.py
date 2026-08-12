#!/usr/bin/env python3
"""Stream only the attention tensors needed by GMR from a sharded checkpoint.

This utility avoids keeping an entire 7B/14B checkpoint on disk. It downloads
one safetensors shard at a time, extracts v_proj/o_proj tensors for selected
adjacent-layer windows, deletes the shard, and writes a compact local checkpoint
understood by gmr_pilot.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file


def choose_windows(num_layers: int, num_windows: int) -> list[int]:
    if num_layers < 2:
        raise ValueError("Need at least two layers")
    if num_windows <= 1:
        return [(num_layers - 2) // 2]
    values = [round(i * (num_layers - 2) / (num_windows - 1)) for i in range(num_windows)]
    return sorted(set(int(x) for x in values))


def tensor_candidates(layer: int) -> list[tuple[str, str]]:
    return [
        (
            f"model.layers.{layer}.self_attn.v_proj.weight",
            f"model.layers.{layer}.self_attn.o_proj.weight",
        ),
        (
            f"transformer.h.{layer}.attn.v_proj.weight",
            f"transformer.h.{layer}.attn.o_proj.weight",
        ),
        (
            f"transformer.blocks.{layer}.attn.v_proj.weight",
            f"transformer.blocks.{layer}.attn.o_proj.weight",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-windows", type=int, default=5)
    parser.add_argument("--windows", default="")
    parser.add_argument("--work-dir", type=Path, default=Path("stream-work"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    config_path = Path(hf_hub_download(
        repo_id=args.model_id,
        filename="config.json",
        revision=args.revision,
        local_dir=args.work_dir,
    ))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    num_layers = int(config["num_hidden_layers"])
    windows = (
        sorted(set(int(x) for x in args.windows.split(",") if x.strip()))
        if args.windows.strip()
        else choose_windows(num_layers, args.num_windows)
    )
    needed_layers = sorted(set(windows + [x + 1 for x in windows]))

    index_path = Path(hf_hub_download(
        repo_id=args.model_id,
        filename="model.safetensors.index.json",
        revision=args.revision,
        local_dir=args.work_dir,
    ))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    key_set = set(weight_map)

    needed_keys: list[str] = []
    for layer in needed_layers:
        resolved = None
        for v_name, o_name in tensor_candidates(layer):
            if v_name in key_set and o_name in key_set:
                resolved = (v_name, o_name)
                break
        if resolved is None:
            raise KeyError(f"Could not resolve v/o tensors for layer {layer}")
        needed_keys.extend(resolved)

    by_shard: dict[str, list[str]] = {}
    for key in needed_keys:
        by_shard.setdefault(weight_map[key], []).append(key)

    selected = {}
    manifest = {
        "model_id": args.model_id,
        "revision": args.revision,
        "windows": windows,
        "needed_layers": needed_layers,
        "needed_keys": needed_keys,
        "source_shards": sorted(by_shard),
    }

    for shard_name, keys in sorted(by_shard.items()):
        print(f"Downloading {shard_name} for {len(keys)} selected tensors", flush=True)
        shard_path = Path(hf_hub_download(
            repo_id=args.model_id,
            filename=shard_name,
            revision=args.revision,
            local_dir=args.work_dir,
        ))
        with safe_open(shard_path, framework="pt", device="cpu") as handle:
            for key in keys:
                selected[key] = handle.get_tensor(key).contiguous()
                print(f"  extracted {key}: {tuple(selected[key].shape)}", flush=True)
        shard_path.unlink(missing_ok=True)

    shutil.copy2(config_path, args.output_dir / "config.json")
    save_file(selected, args.output_dir / "selected-model.safetensors")
    (args.output_dir / "materialization_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
