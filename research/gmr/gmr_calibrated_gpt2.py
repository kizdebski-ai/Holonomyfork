#!/usr/bin/env python3
"""Run calibrated GMR with unprefixed GPT-2 tensor names."""
import gmr_cross_model as cross

_original = cross.resolve_and_load


def resolve_and_load(store, architecture, layer):
    keys = set(store.keys())
    qkv = f"h.{layer}.attn.c_attn.weight"
    out = f"h.{layer}.attn.c_proj.weight"
    if qkv in keys and out in keys:
        return (
            cross.split_gpt2_conv1d(store, architecture, qkv, out),
            "gpt2_conv1d_unprefixed",
        )
    return _original(store, architecture, layer)


cross.resolve_and_load = resolve_and_load

import gmr_calibrated as calibrated

if __name__ == "__main__":
    raise SystemExit(calibrated.main())
