#!/usr/bin/env python3
"""RUN 01 static TEG/GMR extractor.

Architecture-agnostic, shard-streaming first pass for the exact checkpoints in
RUN_01_MAIN_COHORT_AND_PMICRO_PLAYGROUND_2026-08-16.md.

The extractor deliberately does not assign capability meaning. It produces:
- exact checkpoint/layout manifest;
- typed tensor atoms and deterministic two-sided CountSketch operators;
- per-layer role moments and operator-valued action kernels;
- degree-bounded noncommutative GMR word Grams/GNS relations;
- exact span-rank/novelty (flatness) profiles in the sketched representation;
- matched singular-spectrum-preserving nulls;
- cross-depth role kernels;
- HA-OFF output only.

The text/vision boundary is respected: vision tensors, token embeddings and LM
heads are excluded from the language-core run unless explicitly requested.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import re
import shutil
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

CANONICAL_ROLES: tuple[str, ...] = (
    "select_q", "select_k", "content_v", "write", "memory_input",
    "memory_gate", "memory_dynamics", "mlp_expand", "mlp_contract",
    "router", "norm", "other_linear", "other_vector",
)
SKIP_SUBSTRINGS = (
    "embed_tokens", "lm_head", "vision", "visual", "image", "audio",
    "multimodal_projector", "mm_projector", "patch_embed",
)
LAYER_RE = re.compile(r"(?:^|\.)(?:layers|layer|blocks|block)\.(\d+)\.(.+)$")
EXPERT_RE = re.compile(r"(?:^|\.)(?:experts|expert)\.(\d+)\.")


def stable_seed(*parts: object) -> int:
    text = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "little") & 0x7FFFFFFF


def text_config(config: Mapping[str, Any]) -> dict[str, Any]:
    for key in ("text_config", "language_config", "llm_config"):
        value = config.get(key)
        if isinstance(value, Mapping):
            return dict(value)
    return dict(config)


def tensor_layer_and_suffix(key: str) -> tuple[int, str] | None:
    if any(token in key.lower() for token in SKIP_SUBSTRINGS):
        return None
    match = LAYER_RE.search(key)
    if not match:
        return None
    return int(match.group(1)), match.group(2)


def canonical_role(key: str, shape: Sequence[int]) -> str:
    name = key.lower()
    if any(token in name for token in ("norm.weight", "layernorm.weight", "layer_norm.weight", "rmsnorm.weight")):
        return "norm"
    if any(token in name for token in ("q_proj", "query_proj", ".query.", "wq.", "qkv_proj")) and "qkv" not in name:
        return "select_q"
    if any(token in name for token in ("k_proj", "key_proj", ".key.", "wk.")):
        return "select_k"
    if any(token in name for token in ("v_proj", "value_proj", ".value.", "wv.")):
        return "content_v"
    if any(token in name for token in ("o_proj", "out_proj", "output_proj", "attention.dense", "attn.proj", "wo.")):
        return "write"
    if any(token in name for token in ("in_proj_qkv", "x_proj", "qkv_proj", "in_proj.weight", "mixer.in_proj")):
        return "memory_input"
    if any(token in name for token in ("in_proj_z", "in_proj_a", "in_proj_b", "gate_proj_z", "output_gate")):
        return "memory_gate"
    if any(token in name for token in (
        "a_log", "dt_bias", "dt_proj", "conv1d", "conv.weight", "state_space", "ssm", "mamba", "delta",
        "decay", "time_step", "time_mix", "recurrent", "x_proj_b", "x_proj_a",
    )):
        return "memory_dynamics"
    if any(token in name for token in (
        "gate_proj", "up_proj", "linear_fc1", "fc1", "dense_h_to_4h", "w1.", "w3.", "intermediate.dense",
        "expand", "input_linear",
    )):
        return "mlp_expand"
    if any(token in name for token in (
        "down_proj", "linear_fc2", "fc2", "dense_4h_to_h", "w2.", "output.dense", "contract",
    )):
        return "mlp_contract"
    if any(token in name for token in ("router", "routing", "router_gate", "gate.weight")) and "mlp" not in name:
        return "router"
    return "other_linear" if len(shape) >= 2 else "other_vector"


def countsketch_spec(size: int, sketch_dim: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    buckets = torch.randint(0, sketch_dim, (size,), generator=generator)
    signs = (torch.randint(0, 2, (size,), generator=generator) * 2 - 1).to(torch.float32)
    return buckets, signs


def matrix_sketch(tensor: torch.Tensor, sketch_dim: int, seed: int, row_chunk: int = 1024) -> np.ndarray:
    if tensor.ndim == 1:
        values = tensor.detach().cpu().to(torch.float32)
        buckets, signs = countsketch_spec(values.numel(), sketch_dim, seed)
        diagonal = torch.zeros(sketch_dim, dtype=torch.float32)
        diagonal.index_add_(0, buckets, values * signs)
        return torch.diag(diagonal).numpy()
    if tensor.ndim < 2:
        tensor = tensor.reshape(1, -1)
    elif tensor.ndim > 2:
        tensor = tensor.reshape(tensor.shape[0], -1)
    rows, cols = tensor.shape
    row_buckets, row_signs = countsketch_spec(rows, sketch_dim, seed + 11)
    col_buckets, col_signs = countsketch_spec(cols, sketch_dim, seed + 29)
    tmp = torch.zeros((sketch_dim, cols), dtype=torch.float32)
    for start in range(0, rows, row_chunk):
        stop = min(rows, start + row_chunk)
        chunk = tensor[start:stop].detach().cpu().to(torch.float32)
        tmp.index_add_(0, row_buckets[start:stop], chunk * row_signs[start:stop, None])
    out = torch.zeros((sketch_dim, sketch_dim), dtype=torch.float32)
    out.index_add_(1, col_buckets, tmp * col_signs[None, :])
    return out.numpy()


def streaming_stats(tensor: torch.Tensor) -> dict[str, float]:
    x = tensor.detach().cpu()
    numel = x.numel(); total = 0.0; total_sq = 0.0; abs_max = 0.0
    flat = x.reshape(-1); chunk = 2_000_000
    for start in range(0, numel, chunk):
        part = flat[start:start + chunk].to(torch.float32)
        total += float(part.sum()); total_sq += float((part * part).sum())
        abs_max = max(abs_max, float(part.abs().max()) if part.numel() else 0.0)
    mean = total / max(numel, 1)
    variance = max(total_sq / max(numel, 1) - mean * mean, 0.0)
    return {"numel": int(numel), "frobenius": math.sqrt(max(total_sq, 0.0)), "mean": mean, "std": math.sqrt(variance), "abs_max": abs_max}


def normalize_operator(operator: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    return operator / max(float(np.linalg.norm(operator)), eps)


@dataclass
class RoleAccumulator:
    count: int
    energy: float
    signed_sum: np.ndarray
    input_action_sum: np.ndarray
    output_action_sum: np.ndarray
    sample_names: list[str]
    sample_sketches: list[np.ndarray]

    @classmethod
    def create(cls, sketch_dim: int) -> "RoleAccumulator":
        zeros = np.zeros((sketch_dim, sketch_dim), dtype=np.float64)
        return cls(0, 0.0, zeros.copy(), zeros.copy(), zeros.copy(), [], [])

    def add(self, name: str, sketch: np.ndarray, frobenius: float, max_samples: int = 32) -> None:
        normalized = normalize_operator(sketch).astype(np.float64)
        weight = frobenius / (1.0 + frobenius)
        self.count += 1; self.energy += frobenius * frobenius
        self.signed_sum += weight * normalized
        self.input_action_sum += normalized.T @ normalized
        self.output_action_sum += normalized @ normalized.T
        if len(self.sample_names) < max_samples:
            self.sample_names.append(name); self.sample_sketches.append(normalized.astype(np.float32))

    def finalize(self) -> dict[str, Any]:
        representative = normalize_operator(self.signed_sum)
        input_action = self.input_action_sum / self.count
        output_action = self.output_action_sum / self.count
        samples = np.stack(self.sample_sketches) if self.sample_sketches else np.zeros((0, representative.shape[0], representative.shape[1]))
        sample_features = samples.reshape(len(samples), -1)
        sample_gram = sample_features @ sample_features.T if len(samples) else np.zeros((0, 0))
        return {"count": self.count, "energy": self.energy, "representative": representative.astype(np.float32), "input_action": input_action.astype(np.float32), "output_action": output_action.astype(np.float32), "sample_names": self.sample_names, "sample_gram": sample_gram.astype(np.float32)}


def enumerate_words(generator_count: int, max_degree: int) -> list[tuple[int, ...]]:
    words: list[tuple[int, ...]] = [()]
    for degree in range(1, max_degree + 1):
        words.extend(itertools.product(range(generator_count), repeat=degree))
    return [tuple(word) for word in words]


def word_maps(generators: Sequence[np.ndarray], words: Sequence[tuple[int, ...]]) -> np.ndarray:
    dim = generators[0].shape[0]; maps = []
    for word in words:
        value = np.eye(dim, dtype=np.float64)
        for index in word:
            value = np.asarray(generators[index], dtype=np.float64) @ value
        maps.append(value)
    return np.stack(maps)


def normalized_gram(features: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    x = features.reshape(features.shape[0], -1).astype(np.float64)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)
    gram = x @ x.T
    return ((gram + gram.T) / 2).astype(np.float32)


def numerical_rank(matrix: np.ndarray, rtol: float = 1e-9, atol: float = 1e-11) -> int:
    if matrix.size == 0: return 0
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = max(atol, rtol * (singular[0] if len(singular) else 0.0))
    return int(np.sum(singular > threshold))


def effective_rank_psd(matrix: np.ndarray, eps: float = 1e-15) -> float:
    values = np.maximum(np.linalg.eigvalsh((matrix + matrix.T) / 2), 0.0)
    total = float(values.sum())
    if total <= eps: return 0.0
    probability = values / total; probability = probability[probability > 0]
    return float(np.exp(-np.sum(probability * np.log(probability))))


def gns_summary(gram: np.ndarray, relation_vectors: int = 16) -> tuple[dict[str, Any], np.ndarray]:
    hermitian = (gram + gram.T) / 2
    values, vectors = np.linalg.eigh(hermitian)
    order = np.argsort(values)[::-1]; values = values[order]; vectors = vectors[:, order]
    threshold = max(1e-11, 1e-9 * max(float(values[0]), 0.0)) if len(values) else 1e-11
    rank = int(np.sum(values > threshold)); relation_dim = len(values) - rank
    relations = vectors[:, rank:rank + min(relation_vectors, relation_dim)].T if relation_dim else np.zeros((0, len(values)))
    return {"rank": rank, "relation_dimension": relation_dim, "threshold": threshold, "eigenvalues": [float(value) for value in values], "effective_rank": effective_rank_psd(hermitian)}, relations.astype(np.float32)


def flatness_profile(generators: Sequence[np.ndarray], max_degree: int = 4) -> dict[str, Any]:
    ranks: list[int] = []; novelty: list[float] = []; previous = np.zeros((0, generators[0].size), dtype=np.float64); first_flat = None
    for degree in range(max_degree + 1):
        words = enumerate_words(len(generators), degree)
        maps = word_maps(generators, words).reshape(len(words), -1)
        ranks.append(numerical_rank(maps))
        exact_words = [word for word in words if len(word) == degree]
        exact_maps = word_maps(generators, exact_words).reshape(len(exact_words), -1)
        if degree == 0 or previous.size == 0:
            max_novelty = 1.0 if degree else 0.0
        else:
            _, _, vh = np.linalg.svd(previous, full_matrices=False)
            rank = numerical_rank(previous); basis = vh[:rank].T if rank else np.zeros((previous.shape[1], 0))
            projection = (exact_maps @ basis) @ basis.T if rank else np.zeros_like(exact_maps)
            residual = np.linalg.norm(exact_maps - projection, axis=1); scale = np.maximum(np.linalg.norm(exact_maps, axis=1), 1e-15)
            max_novelty = float(np.max(residual / scale)) if len(residual) else 0.0
        novelty.append(max_novelty)
        if degree > 0 and ranks[-1] == ranks[-2] and max_novelty <= 1e-8 and first_flat is None: first_flat = degree
        previous = maps
    return {"ranks": ranks, "max_novelty": novelty, "first_flat_degree": first_flat}


def random_orthogonal(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed); q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    signs = np.sign(np.diag(r)); signs[signs == 0] = 1
    return q * signs


def matched_null(generators: Sequence[np.ndarray], seed: int) -> list[np.ndarray]:
    return [random_orthogonal(op.shape[0], seed + 2*i) @ op @ random_orthogonal(op.shape[1], seed + 2*i + 1).T for i, op in enumerate(generators)]


def centered_kernel_alignment(first: np.ndarray, second: np.ndarray, eps: float = 1e-15) -> float:
    n = first.shape[0]; center = np.eye(n) - np.ones((n, n)) / n
    a = center @ first @ center; b = center @ second @ center
    return float(np.vdot(a, b).real / max(float(np.linalg.norm(a) * np.linalg.norm(b)), eps))


def relation_overlap(first: np.ndarray, second: np.ndarray) -> float:
    def basis(gram: np.ndarray) -> np.ndarray:
        values, vectors = np.linalg.eigh((gram + gram.T) / 2)
        threshold = max(1e-11, 1e-9 * max(float(values.max(initial=0.0)), 0.0))
        return vectors[:, values <= threshold]
    a = basis(first); b = basis(second)
    if a.shape[1] == 0 and b.shape[1] == 0: return 1.0
    if a.shape[1] == 0 or b.shape[1] == 0: return 0.0
    singular = np.linalg.svd(a.T @ b, compute_uv=False)
    return float(np.mean(singular * singular))


def extract_index(repo_id: str, revision: str, work: Path) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    config_path = hf_hub_download(repo_id, "config.json", revision=revision, cache_dir=work / "meta_cache")
    config = json.loads(Path(config_path).read_text()); info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    files = [item.rfilename for item in info.siblings]
    index_name = next((name for name in files if name.endswith(".safetensors.index.json")), None)
    if index_name:
        index_path = hf_hub_download(repo_id, index_name, revision=revision, cache_dir=work / "meta_cache")
        index = json.loads(Path(index_path).read_text())
        return config, dict(index["weight_map"]), sorted(set(index["weight_map"].values()))
    safetensors_files = sorted(name for name in files if name.endswith(".safetensors"))
    if not safetensors_files: raise FileNotFoundError("No safetensors weights")
    weight_map: dict[str, str] = {}
    for filename in safetensors_files:
        shard_cache = work / "index_shard"; path = hf_hub_download(repo_id, filename, revision=revision, cache_dir=shard_cache)
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys(): weight_map[key] = filename
        shutil.rmtree(shard_cache, ignore_errors=True)
    return config, weight_map, safetensors_files


def iter_shard_tensors(repo_id: str, revision: str, weight_map: Mapping[str, str], shards: Sequence[str], work: Path) -> Iterator[tuple[str, torch.Tensor]]:
    keys_by_shard: dict[str, list[str]] = defaultdict(list)
    for key, shard in weight_map.items(): keys_by_shard[shard].append(key)
    for shard_index, filename in enumerate(shards):
        shard_cache = work / f"shard_{shard_index:04d}"; path = hf_hub_download(repo_id, filename, revision=revision, cache_dir=shard_cache)
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in sorted(keys_by_shard[filename]): yield key, handle.get_tensor(key)
        shutil.rmtree(shard_cache, ignore_errors=True); gc.collect()


def serialize_word(word: tuple[int, ...], labels: Sequence[str]) -> str:
    return "I" if not word else "·".join(labels[index] for index in word)


def run(args: argparse.Namespace) -> None:
    started = time.time(); output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="run01_static_")); work.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(args.model_id); revision = args.revision or info.sha
    config, weight_map, shards = extract_index(args.model_id, revision, work); cfg = text_config(config)
    declared_layers = int(cfg.get("num_hidden_layers", cfg.get("num_layers", 0)) or 0); sketch_dim = args.sketch_dim
    accumulators: dict[int, dict[str, RoleAccumulator]] = defaultdict(dict); tensor_rows: list[dict[str, Any]] = []
    for key, tensor in iter_shard_tensors(args.model_id, revision, weight_map, shards, work):
        parsed = tensor_layer_and_suffix(key)
        if parsed is None: continue
        layer, suffix = parsed; shape = tuple(int(value) for value in tensor.shape); role = canonical_role(suffix, shape)
        stats = streaming_stats(tensor); sketch = matrix_sketch(tensor, sketch_dim, stable_seed("sketch", role, shape))
        accumulators[layer].setdefault(role, RoleAccumulator.create(sketch_dim)).add(key, sketch, stats["frobenius"], max_samples=args.max_role_samples)
        expert_match = EXPERT_RE.search(key)
        tensor_rows.append({"layer": layer, "role": role, "name": key, "shape": "x".join(map(str, shape)), "expert": int(expert_match.group(1)) if expert_match else "", **stats})
        del tensor; gc.collect()
    layers = sorted(accumulators)
    if not layers: raise RuntimeError("No language-core layer tensors were recognized")
    role_index = {role: index for index, role in enumerate(CANONICAL_ROLES)}
    role_mask = np.zeros((len(layers), len(CANONICAL_ROLES)), dtype=np.uint8); role_count = np.zeros_like(role_mask, dtype=np.int32); role_energy = np.zeros_like(role_mask, dtype=np.float64)
    representative = np.zeros((len(layers), len(CANONICAL_ROLES), sketch_dim, sketch_dim), dtype=np.float32); input_action = np.zeros_like(representative); output_action = np.zeros_like(representative)
    layer_summaries: list[dict[str, Any]] = []; gmr_dir = output / "layers"; gmr_dir.mkdir(exist_ok=True)
    words = enumerate_words(len(CANONICAL_ROLES), args.word_degree); word_labels = [serialize_word(word, CANONICAL_ROLES) for word in words]
    for layer_position, layer in enumerate(layers):
        for role, accumulator in accumulators[layer].items():
            data = accumulator.finalize(); index = role_index[role]
            role_mask[layer_position, index] = 1; role_count[layer_position, index] = int(data["count"]); role_energy[layer_position, index] = float(data["energy"])
            representative[layer_position, index] = np.asarray(data["representative"]); input_action[layer_position, index] = np.asarray(data["input_action"]); output_action[layer_position, index] = np.asarray(data["output_action"])
        generators = [representative[layer_position, i].astype(np.float64) for i in range(len(CANONICAL_ROLES))]
        maps = word_maps(generators, words); gram = normalized_gram(maps); gns, relations = gns_summary(gram, relation_vectors=args.relation_vectors)
        flatness = flatness_profile(generators, max_degree=args.flatness_degree)
        null_gram = normalized_gram(word_maps(matched_null(generators, stable_seed(args.model_id, layer, "null")), words))
        null_distance = float(np.linalg.norm(gram / max(np.linalg.norm(gram), 1e-15) - null_gram / max(np.linalg.norm(null_gram), 1e-15)))
        np.savez_compressed(gmr_dir / f"layer_{layer:04d}.npz", role_mask=role_mask[layer_position], role_count=role_count[layer_position], role_energy=role_energy[layer_position], representative=representative[layer_position], input_action=input_action[layer_position], output_action=output_action[layer_position], word_labels=np.asarray(word_labels), word_gram=gram, gns_relations=relations, trace_invariants=np.asarray([np.trace(value) / sketch_dim for value in maps], dtype=np.float64), null_word_gram=null_gram)
        layer_summaries.append({"layer": layer, "normalized_depth": layer / max((declared_layers or max(layers) + 1) - 1, 1), "roles_present": [role for role in CANONICAL_ROLES if role_mask[layer_position, role_index[role]]], "gns": gns, "flatness": flatness, "null": {"normalized_distance": null_distance, "centered_alignment": centered_kernel_alignment(gram, null_gram), "relation_overlap": relation_overlap(gram, null_gram)}})
    depth_role_grams: dict[str, np.ndarray] = {}
    for role, index in role_index.items():
        features = np.concatenate([representative[:, index].reshape(len(layers), -1), input_action[:, index].reshape(len(layers), -1), output_action[:, index].reshape(len(layers), -1)], axis=1)
        depth_role_grams[role] = normalized_gram(features)
    np.savez_compressed(output / "static_atlas.npz", layer_indices=np.asarray(layers, dtype=np.int32), role_labels=np.asarray(CANONICAL_ROLES), role_mask=role_mask, role_count=role_count, role_energy=role_energy, representative=representative, input_action=input_action, output_action=output_action, **{f"depth_gram__{role}": matrix for role, matrix in depth_role_grams.items()})
    with (output / "tensor_inventory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tensor_rows[0])); writer.writeheader(); writer.writerows(tensor_rows)
    (output / "layer_summary.json").write_text(json.dumps(layer_summaries, indent=2))
    manifest = {"schema": "run01-static-gmr-v1", "model_id": args.model_id, "revision": revision, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_seconds": time.time() - started, "config": config, "text_config": cfg, "declared_num_hidden_layers": declared_layers, "observed_layers": layers, "sketch_dim": sketch_dim, "canonical_roles": list(CANONICAL_ROLES), "word_degree": args.word_degree, "flatness_degree": args.flatness_degree, "shards": shards, "tensor_count": len(tensor_rows), "ha_enabled": False, "loss_ledger": {"checkpoint_manifest": "exact, pinned by revision and tensor inventory", "tensor_statistics": "exact for recognized non-embedding language-core tensors", "tensor_operator_sketch": "controlled lossy two-sided CountSketch; source tensor remains pinned", "role_moment": "second-moment aggregate over all recognized tensors of a canonical role", "role_representative": "directional norm-weighted representative; observer-dependent and separately labelled", "word_gmr": "exact within finite sketched generator representation and declared truncation degree", "matched_null": "preserves singular values of each sketched generator, destroys relative orientation", "capability": "not measured or inferred"}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)); (output / "README.md").write_text(f"# RUN01 static GMR — {args.model_id}\n\nPinned revision: `{revision}`\n\nHA is OFF. No capability interpretation is made.\n")
    if not args.keep_work_dir and not args.work_dir: shutil.rmtree(work, ignore_errors=True)


def self_test() -> None:
    tensor = torch.arange(24, dtype=torch.float32).reshape(4, 6); first = matrix_sketch(tensor, 4, 7); second = matrix_sketch(tensor, 4, 7); assert np.allclose(first, second)
    generators = [normalize_operator(np.array([[1.0, 1.0], [0.0, 1.0]])), normalize_operator(np.array([[0.0, 1.0], [-1.0, 0.0]]))]
    words = enumerate_words(2, 2); gram = normalized_gram(word_maps(generators, words)); assert np.min(np.linalg.eigvalsh((gram + gram.T) / 2)) > -1e-5
    gns, _ = gns_summary(gram); assert gns["rank"] > 0; flat = flatness_profile(generators, 4); assert len(flat["ranks"]) == 5
    print(json.dumps({"self_test": "ok", "word_count": len(words), "gns_rank": gns["rank"], "flatness": flat}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(); parser.add_argument("--model-id"); parser.add_argument("--revision"); parser.add_argument("--output-dir"); parser.add_argument("--work-dir"); parser.add_argument("--sketch-dim", type=int, default=12); parser.add_argument("--word-degree", type=int, default=2); parser.add_argument("--flatness-degree", type=int, default=4); parser.add_argument("--relation-vectors", type=int, default=16); parser.add_argument("--max-role-samples", type=int, default=32); parser.add_argument("--keep-work-dir", action="store_true"); parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test and (not args.model_id or not args.output_dir): parser.error("--model-id and --output-dir are required")
    return args


if __name__ == "__main__":
    arguments = parse_args(); self_test() if arguments.self_test else run(arguments)
