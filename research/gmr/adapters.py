"""Architecture adapters and memory-mapped safetensor access for GMR.

Only attention value/output parameters are loaded.  No Transformer module is
instantiated and no forward pass is executed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open

from .core import HeadFactor


@dataclass(frozen=True)
class ModelGeometry:
    model_type: str
    architecture: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int


class SafeTensorStore:
    """Read named tensors from a single or sharded safetensors checkpoint."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(self.model_dir)

        index_path = self.model_dir / "model.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = dict(index["weight_map"])
            self.files = sorted(set(self.weight_map.values()))
        else:
            candidates = sorted(self.model_dir.glob("*.safetensors"))
            candidates = [p for p in candidates if not p.name.startswith("adapter")]
            if not candidates:
                raise FileNotFoundError(
                    f"No model.safetensors index or safetensor file in {self.model_dir}"
                )
            if len(candidates) > 1:
                weight_map: dict[str, str] = {}
                for path in candidates:
                    with safe_open(path, framework="pt", device="cpu") as handle:
                        for key in handle.keys():
                            if key in weight_map:
                                raise ValueError(f"Duplicate tensor key {key}")
                            weight_map[key] = path.name
                self.weight_map = weight_map
                self.files = [p.name for p in candidates]
            else:
                path = candidates[0]
                with safe_open(path, framework="pt", device="cpu") as handle:
                    self.weight_map = {key: path.name for key in handle.keys()}
                self.files = [path.name]

    def keys(self) -> set[str]:
        return set(self.weight_map)

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get_many(
        self,
        names: Iterable[str],
        *,
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        names = list(names)
        missing = [name for name in names if name not in self.weight_map]
        if missing:
            preview = ", ".join(missing[:5])
            raise KeyError(f"Missing tensors: {preview}")

        by_file: dict[str, list[str]] = {}
        for name in names:
            by_file.setdefault(self.weight_map[name], []).append(name)

        result: dict[str, torch.Tensor] = {}
        for filename, file_names in by_file.items():
            path = self.model_dir / filename
            with safe_open(path, framework="pt", device="cpu") as handle:
                for name in file_names:
                    tensor = handle.get_tensor(name)
                    result[name] = tensor.to(dtype=dtype).contiguous()
        return result


class BaseOVAdapter:
    """Base class for extracting low-rank effective OV head factors."""

    def __init__(self, model_dir: str | Path, config: dict, store: SafeTensorStore):
        self.model_dir = Path(model_dir)
        self.config = config
        self.store = store
        self.geometry = self._geometry()

    def _geometry(self) -> ModelGeometry:
        raise NotImplementedError

    def load_layer(self, layer: int) -> list[HeadFactor]:
        raise NotImplementedError

    def validate_layer(self, layer: int) -> None:
        if layer < 0 or layer >= self.geometry.num_layers:
            raise IndexError(
                f"Layer {layer} outside [0, {self.geometry.num_layers - 1}]"
            )


class LlamaLikeOVAdapter(BaseOVAdapter):
    """Llama/Qwen/Mistral/Gemma/OLMo-style separate v_proj and o_proj."""

    layer_prefixes = (
        "model.layers.{layer}.self_attn",
        "transformer.blocks.{layer}.attention",
    )

    def _find_prefix(self) -> str:
        for template in self.layer_prefixes:
            prefix = template.format(layer=0)
            if self.store.has(f"{prefix}.v_proj.weight") and self.store.has(
                f"{prefix}.o_proj.weight"
            ):
                return template
        raise KeyError("Could not find separate v_proj/o_proj attention weights")

    def _geometry(self) -> ModelGeometry:
        self.layer_prefix = self._find_prefix()
        hidden = int(self.config.get("hidden_size", self.config.get("d_model")))
        heads = int(self.config.get("num_attention_heads", self.config.get("n_heads")))
        kv_heads = int(self.config.get("num_key_value_heads", heads))
        head_dim = int(self.config.get("head_dim", hidden // heads))
        layers = int(
            self.config.get("num_hidden_layers", self.config.get("n_layers"))
        )
        if heads % kv_heads != 0:
            raise ValueError(f"GQA heads {heads} not divisible by KV heads {kv_heads}")
        return ModelGeometry(
            model_type=str(self.config.get("model_type", "llama_like")),
            architecture="separate-v-o",
            num_layers=layers,
            hidden_size=hidden,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
        )

    def load_layer(self, layer: int) -> list[HeadFactor]:
        self.validate_layer(layer)
        prefix = self.layer_prefix.format(layer=layer)
        v_name = f"{prefix}.v_proj.weight"
        o_name = f"{prefix}.o_proj.weight"
        tensors = self.store.get_many([v_name, o_name])
        v_weight = tensors[v_name]
        o_weight = tensors[o_name]

        g = self.geometry
        expected_v_rows = g.num_key_value_heads * g.head_dim
        expected_o_cols = g.num_attention_heads * g.head_dim
        if v_weight.shape != (expected_v_rows, g.hidden_size):
            raise ValueError(
                f"Unexpected V shape at layer {layer}: {tuple(v_weight.shape)}, "
                f"expected {(expected_v_rows, g.hidden_size)}"
            )
        if o_weight.shape != (g.hidden_size, expected_o_cols):
            raise ValueError(
                f"Unexpected O shape at layer {layer}: {tuple(o_weight.shape)}, "
                f"expected {(g.hidden_size, expected_o_cols)}"
            )

        group_size = g.num_attention_heads // g.num_key_value_heads
        heads: list[HeadFactor] = []
        for head_index in range(g.num_attention_heads):
            kv_index = head_index // group_size
            start_q = head_index * g.head_dim
            start_kv = kv_index * g.head_dim
            o = o_weight[:, start_q : start_q + g.head_dim].contiguous()
            v = v_weight[start_kv : start_kv + g.head_dim, :].contiguous()
            heads.append(
                HeadFactor(
                    o=o,
                    v=v,
                    label=f"L{layer}:H{head_index}:KV{kv_index}",
                    group=f"KV{kv_index}",
                )
            )
        return heads


class GPTNeoXOVAdapter(BaseOVAdapter):
    """GPT-NeoX/Pythia fused per-head QKV layout."""

    def _geometry(self) -> ModelGeometry:
        hidden = int(self.config["hidden_size"])
        heads = int(self.config["num_attention_heads"])
        layers = int(self.config["num_hidden_layers"])
        if hidden % heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        return ModelGeometry(
            model_type=str(self.config.get("model_type", "gpt_neox")),
            architecture="gpt-neox-fused-qkv",
            num_layers=layers,
            hidden_size=hidden,
            num_attention_heads=heads,
            num_key_value_heads=heads,
            head_dim=hidden // heads,
        )

    def load_layer(self, layer: int) -> list[HeadFactor]:
        self.validate_layer(layer)
        prefix = f"gpt_neox.layers.{layer}.attention"
        qkv_name = f"{prefix}.query_key_value.weight"
        dense_name = f"{prefix}.dense.weight"
        tensors = self.store.get_many([qkv_name, dense_name])
        qkv = tensors[qkv_name]
        dense = tensors[dense_name]
        g = self.geometry

        if qkv.shape != (3 * g.hidden_size, g.hidden_size):
            raise ValueError(
                f"Unexpected GPT-NeoX QKV shape {tuple(qkv.shape)} at layer {layer}"
            )
        if dense.shape != (g.hidden_size, g.hidden_size):
            raise ValueError(
                f"Unexpected GPT-NeoX dense shape {tuple(dense.shape)} at layer {layer}"
            )

        qkv_by_head = qkv.reshape(
            g.num_attention_heads, 3 * g.head_dim, g.hidden_size
        )
        heads: list[HeadFactor] = []
        for head_index in range(g.num_attention_heads):
            v = qkv_by_head[
                head_index, 2 * g.head_dim : 3 * g.head_dim, :
            ].contiguous()
            start = head_index * g.head_dim
            o = dense[:, start : start + g.head_dim].contiguous()
            heads.append(
                HeadFactor(
                    o=o,
                    v=v,
                    label=f"L{layer}:H{head_index}",
                    group=f"H{head_index}",
                )
            )
        return heads


class OPTOVAdapter(BaseOVAdapter):
    """OPT-style decoder with separate v_proj and out_proj."""

    def _geometry(self) -> ModelGeometry:
        hidden = int(self.config["hidden_size"])
        heads = int(self.config["num_attention_heads"])
        layers = int(self.config["num_hidden_layers"])
        return ModelGeometry(
            model_type=str(self.config.get("model_type", "opt")),
            architecture="opt-separate-v-out",
            num_layers=layers,
            hidden_size=hidden,
            num_attention_heads=heads,
            num_key_value_heads=heads,
            head_dim=hidden // heads,
        )

    def load_layer(self, layer: int) -> list[HeadFactor]:
        self.validate_layer(layer)
        prefix = f"model.decoder.layers.{layer}.self_attn"
        v_name = f"{prefix}.v_proj.weight"
        o_name = f"{prefix}.out_proj.weight"
        tensors = self.store.get_many([v_name, o_name])
        v_weight = tensors[v_name]
        o_weight = tensors[o_name]
        g = self.geometry
        heads: list[HeadFactor] = []
        for head_index in range(g.num_attention_heads):
            start = head_index * g.head_dim
            o = o_weight[:, start : start + g.head_dim].contiguous()
            v = v_weight[start : start + g.head_dim, :].contiguous()
            heads.append(
                HeadFactor(
                    o=o,
                    v=v,
                    label=f"L{layer}:H{head_index}",
                    group=f"H{head_index}",
                )
            )
        return heads


def load_config(model_dir: str | Path) -> dict:
    path = Path(model_dir) / "config.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def create_adapter(model_dir: str | Path) -> BaseOVAdapter:
    """Autodetect one of the explicitly supported checkpoint layouts."""

    config = load_config(model_dir)
    store = SafeTensorStore(model_dir)
    keys = store.keys()
    model_type = str(config.get("model_type", "")).lower()

    if any(key.startswith("gpt_neox.layers.0.attention.query_key_value") for key in keys):
        return GPTNeoXOVAdapter(model_dir, config, store)

    if any(key.startswith("model.decoder.layers.0.self_attn.v_proj") for key in keys):
        return OPTOVAdapter(model_dir, config, store)

    if any(
        key.startswith("model.layers.0.self_attn.v_proj")
        or key.startswith("transformer.blocks.0.attention.v_proj")
        for key in keys
    ):
        return LlamaLikeOVAdapter(model_dir, config, store)

    sample = sorted(keys)[:20]
    raise NotImplementedError(
        f"Unsupported model_type={model_type!r}; first tensor keys: {sample}"
    )
