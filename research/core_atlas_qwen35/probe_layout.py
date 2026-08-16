#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    config_path = Path(hf_hub_download(args.model_id, "config.json"))
    config = json.loads(config_path.read_text())
    index_path = Path(hf_hub_download(args.model_id, "model.safetensors.index.json"))
    index = json.loads(index_path.read_text())
    keys = sorted(index["weight_map"])
    layer_keys = [k for k in keys if ".layers.0." in k]
    prefixes = sorted({k.split(".layers.0.")[0] for k in layer_keys})
    layer_suffixes = sorted(k.split(".layers.0.", 1)[1] for k in layer_keys)
    files = sorted(set(index["weight_map"].values()))
    payload = {
        "model_id": args.model_id,
        "config": config,
        "weight_count": len(keys),
        "layer_prefixes": prefixes,
        "layer_0_suffixes": layer_suffixes,
        "safetensor_file_count": len(files),
        "safetensor_files": files,
        "first_keys": keys[:100],
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
