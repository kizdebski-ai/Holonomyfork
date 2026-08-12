#!/usr/bin/env python3
"""Fixed-head robustness wrapper for gmr_pilot.py.

Selects an evenly spaced, deterministic budget of effective query-head OV
operators in every analysed layer. The orbit null still preserves all V-sharing
relations among selected heads from the same KV group. This gives every model
the same path-space dimension while keeping the underlying GMR implementation
unchanged.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("gmr_core", HERE / "gmr_pilot.py")
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Cannot load gmr_pilot.py")
core = importlib.util.module_from_spec(SPEC)
# Dataclass decoration consults sys.modules while the module is executing.
sys.modules[SPEC.name] = core
SPEC.loader.exec_module(core)

HEAD_BUDGET = int(os.environ.get("GMR_HEAD_BUDGET", "8"))
if HEAD_BUDGET < 1:
    raise ValueError("GMR_HEAD_BUDGET must be positive")

_original_load = core.load_ov_factors


def _indices(heads: int, budget: int) -> list[int]:
    if heads <= budget:
        return list(range(heads))
    # Midpoints of equal-width bins: deterministic, unique, and spread across
    # the complete query-head ordering.
    selected = [int(math.floor((index + 0.5) * heads / budget)) for index in range(budget)]
    if len(set(selected)) != budget:
        raise RuntimeError(f"Head selection produced duplicates: {selected}")
    return selected


def selected_load(store: Any, architecture: Any, layer: int):
    factors = _original_load(store, architecture, layer)
    chosen = _indices(factors.O.shape[0], HEAD_BUDGET)
    original_group_size = factors.group_size
    output = core.Factors(
        O=factors.O[chosen].contiguous(),
        V=factors.V[chosen].contiguous(),
        group_size=1,
    )
    # Dataclasses here are not slotted, so attach the exact surviving KV-group
    # partition for the null generator. Sorted head indices make groups
    # contiguous, including partial groups.
    output.group_ids = [head // original_group_size for head in chosen]
    output.original_head_ids = chosen
    return output


def selected_orbit_null(factors: Any, generator: torch.Generator, sweeps: int):
    O, V = factors.O.clone(), factors.V.clone()
    heads = O.shape[0]
    group_ids = getattr(
        factors,
        "group_ids",
        [head // max(int(factors.group_size), 1) for head in range(heads)],
    )
    start = 0
    while start < heads:
        end = start + 1
        while end < heads and group_ids[end] == group_ids[start]:
            end += 1
        head_slice = slice(start, end)
        for _ in range(sweeps):
            core._apply_givens_sweep_group(O, V, head_slice, generator)
        start = end
    output = core.Factors(O=O, V=V, group_size=1)
    output.group_ids = list(group_ids)
    output.original_head_ids = list(getattr(factors, "original_head_ids", range(heads)))
    return output


core.load_ov_factors = selected_load
core.structured_orbit_null = selected_orbit_null

if __name__ == "__main__":
    raise SystemExit(core.main())
