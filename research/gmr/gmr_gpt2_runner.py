#!/usr/bin/env python3
"""Compatibility wrapper for unprefixed GPT-2 checkpoint tensor names."""
import gmr_cross_model as base

_original = base.resolve_and_load


def resolve_and_load(store, architecture, layer):
    keys = set(store.keys())
    qkv = f"h.{layer}.attn.c_attn.weight"
    out = f"h.{layer}.attn.c_proj.weight"
    if qkv in keys and out in keys:
        return (
            base.split_gpt2_conv1d(store, architecture, qkv, out),
            "gpt2_conv1d_unprefixed",
        )
    return _original(store, architecture, layer)


base.resolve_and_load = resolve_and_load

if __name__ == "__main__":
    raise SystemExit(base.main())
