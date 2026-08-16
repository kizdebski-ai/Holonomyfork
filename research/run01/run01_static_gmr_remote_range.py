#!/usr/bin/env python3
"""Remote-range transport for RUN01 static GMR.

Large single-file safetensors checkpoints can fail to mmap inside a 16 GiB
runner even though the mathematical extractor needs only one tensor at a time.
This wrapper reuses run01_static_gmr.py unchanged, replacing only the storage
transport. Safetensors headers are parsed remotely and each recognized
language-core tensor is read by byte range. No architectural or mathematical
choice is changed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import struct
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

BASE_PATH = Path(__file__).with_name("run01_static_gmr.py")
spec = importlib.util.spec_from_file_location("run01_static_gmr_base", BASE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot import {BASE_PATH}")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)

DTYPES: dict[str, tuple[np.dtype, int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("i1"), 1),
    "U8": (np.dtype("u1"), 1),
    "BOOL": (np.dtype("u1"), 1),
}


def remote_path(repo_id: str, revision: str, filename: str) -> str:
    return f"hf://{repo_id}@{revision}/{filename}"


def read_header(handle) -> tuple[dict[str, Any], int]:
    handle.seek(0)
    prefix = handle.read(8)
    if len(prefix) != 8:
        raise RuntimeError("Truncated safetensors prefix")
    header_length = struct.unpack("<Q", prefix)[0]
    header_bytes = handle.read(header_length)
    if len(header_bytes) != header_length:
        raise RuntimeError("Truncated safetensors header")
    return json.loads(header_bytes), 8 + header_length


def bytes_to_tensor(payload: bytes, dtype_name: str, shape: Sequence[int]) -> torch.Tensor:
    if dtype_name not in DTYPES:
        raise NotImplementedError(f"Unsupported safetensors dtype {dtype_name}")
    dtype, width = DTYPES[dtype_name]
    expected = int(np.prod(shape, dtype=np.int64)) * width
    if len(payload) != expected:
        raise RuntimeError(f"Tensor payload mismatch: got {len(payload)}, expected {expected}")
    values = np.frombuffer(payload, dtype=dtype)
    if dtype_name == "BF16":
        # Exact BF16 -> FP32 conversion by installing the words as high bits.
        values = (values.astype(np.uint32) << 16).view(np.float32)
    elif dtype_name == "BOOL":
        values = values.astype(np.bool_)
    array = values.reshape(tuple(int(value) for value in shape))
    return torch.from_numpy(array)


def extract_index(repo_id: str, revision: str, work: Path):
    config_path = hf_hub_download(
        repo_id,
        "config.json",
        revision=revision,
        cache_dir=work / "meta_cache",
    )
    config = json.loads(Path(config_path).read_text())
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    files = [item.rfilename for item in info.siblings]
    index_name = next((name for name in files if name.endswith(".safetensors.index.json")), None)
    if index_name:
        index_path = hf_hub_download(
            repo_id,
            index_name,
            revision=revision,
            cache_dir=work / "meta_cache",
        )
        index = json.loads(Path(index_path).read_text())
        weight_map = dict(index["weight_map"])
        return config, weight_map, sorted(set(weight_map.values()))
    shards = sorted(name for name in files if name.endswith(".safetensors"))
    if not shards:
        raise FileNotFoundError("No safetensors files")
    fs = HfFileSystem()
    weight_map: dict[str, str] = {}
    for filename in shards:
        with fs.open(remote_path(repo_id, revision, filename), "rb", block_size=8 * 1024 * 1024) as handle:
            header, _ = read_header(handle)
        for key in header:
            if key != "__metadata__":
                weight_map[key] = filename
    return config, weight_map, shards


def iter_shard_tensors(
    repo_id: str,
    revision: str,
    weight_map: Mapping[str, str],
    shards: Sequence[str],
    work: Path,
) -> Iterator[tuple[str, torch.Tensor]]:
    del work  # storage is remote-range; no large local cache is created.
    fs = HfFileSystem()
    keys_by_shard: dict[str, list[str]] = {filename: [] for filename in shards}
    for key, filename in weight_map.items():
        # The base extractor would discard these after loading; skip before IO.
        if base.tensor_layer_and_suffix(key) is not None:
            keys_by_shard.setdefault(filename, []).append(key)
    for filename in shards:
        with fs.open(remote_path(repo_id, revision, filename), "rb", block_size=16 * 1024 * 1024) as handle:
            header, data_start = read_header(handle)
            ordered = sorted(
                keys_by_shard.get(filename, []),
                key=lambda key: int(header[key]["data_offsets"][0]),
            )
            for key in ordered:
                metadata = header[key]
                start, end = (int(value) for value in metadata["data_offsets"])
                handle.seek(data_start + start)
                payload = handle.read(end - start)
                yield key, bytes_to_tensor(payload, metadata["dtype"], metadata["shape"])


def main() -> None:
    base.extract_index = extract_index
    base.iter_shard_tensors = iter_shard_tensors
    args = base.parse_args()
    if args.self_test:
        base.self_test()
    else:
        base.run(args)


if __name__ == "__main__":
    main()
