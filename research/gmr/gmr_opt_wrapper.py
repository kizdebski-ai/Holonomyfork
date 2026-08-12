#!/usr/bin/env python3
"""Compatibility wrapper for OPT checkpoints.

OPT names the attention output projection `self_attn.out_proj.weight` rather
than `self_attn.o_proj.weight`. The core GMR implementation is otherwise
compatible with the separate Q/K/V layout.
"""
from __future__ import annotations

import gmr_pilot as core

_original_find_unique = core._find_unique


def _find_unique_opt(keys, suffixes, layer):
    if list(suffixes) == ["self_attn.o_proj.weight"]:
        suffixes = ["self_attn.o_proj.weight", "self_attn.out_proj.weight"]
    return _original_find_unique(keys, suffixes, layer)


core._find_unique = _find_unique_opt

if __name__ == "__main__":
    raise SystemExit(core.main())
