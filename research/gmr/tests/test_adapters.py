from __future__ import annotations

import json

import torch
from safetensors.torch import save_file

from research.gmr.adapters import create_adapter


def test_llama_like_gqa_adapter(tmp_path) -> None:
    config = {
        "model_type": "qwen2",
        "hidden_size": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    tensors = {}
    for layer in range(2):
        v = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8) + 100 * layer
        o = torch.arange(8 * 8, dtype=torch.float32).reshape(8, 8) + 1000 * layer
        tensors[f"model.layers.{layer}.self_attn.v_proj.weight"] = v
        tensors[f"model.layers.{layer}.self_attn.o_proj.weight"] = o
    save_file(tensors, tmp_path / "model.safetensors")

    adapter = create_adapter(tmp_path)
    heads = adapter.load_layer(0)
    assert len(heads) == 4
    assert heads[0].group == "KV0"
    assert heads[1].group == "KV0"
    assert heads[2].group == "KV1"
    assert torch.equal(heads[0].v, heads[1].v)
    assert not torch.equal(heads[0].o, heads[1].o)


def test_gpt_neox_fused_qkv_adapter(tmp_path) -> None:
    config = {
        "model_type": "gpt_neox",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    tensors = {}
    for layer in range(2):
        qkv = torch.arange(24 * 8, dtype=torch.float32).reshape(24, 8)
        dense = torch.arange(8 * 8, dtype=torch.float32).reshape(8, 8)
        tensors[f"gpt_neox.layers.{layer}.attention.query_key_value.weight"] = qkv
        tensors[f"gpt_neox.layers.{layer}.attention.dense.weight"] = dense
    save_file(tensors, tmp_path / "model.safetensors")

    adapter = create_adapter(tmp_path)
    heads = adapter.load_layer(0)
    assert len(heads) == 2
    qkv = tensors["gpt_neox.layers.0.attention.query_key_value.weight"]
    expected_v0 = qkv.reshape(2, 12, 8)[0, 8:12, :]
    assert torch.equal(heads[0].v, expected_v0)
    assert heads[0].o.shape == (8, 4)
