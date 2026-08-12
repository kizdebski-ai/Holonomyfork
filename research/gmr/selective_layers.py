#!/usr/bin/env python3
"""Download only safetensor shards needed for selected Transformer layers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--layers", required=True, help="Comma-separated layer indices")
    p.add_argument("--local-dir", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    a = parse_args()
    a.local_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("config.json", "model.safetensors.index.json"):
        hf_hub_download(
            repo_id=a.model_id,
            filename=filename,
            revision=a.revision,
            local_dir=a.local_dir,
        )
    index_path = a.local_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    layers = [int(x) for x in a.layers.split(",") if x.strip()]
    suffixes = (
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.out_proj.weight",
        "attention.query_key_value.weight",
        "attention.dense.weight",
    )
    selected_keys: list[str] = []
    for layer in layers:
        matches = [
            key
            for key in weight_map
            if f".layers.{layer}." in key or f".h.{layer}." in key
            if key.endswith(suffixes)
        ]
        if not matches:
            raise RuntimeError(f"No supported attention tensors found for layer {layer}")
        selected_keys.extend(matches)
    shards = sorted({weight_map[key] for key in selected_keys})
    print(json.dumps({"layers": layers, "keys": selected_keys, "shards": shards}, indent=2))
    for shard in shards:
        hf_hub_download(
            repo_id=a.model_id,
            filename=shard,
            revision=a.revision,
            local_dir=a.local_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
