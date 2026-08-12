#!/usr/bin/env python3
"""Fetch the frozen Open LLM Leaderboard v2 contents table for GMR candidates."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from huggingface_hub import snapshot_download

CANDIDATES = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-7B",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-14B",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-360M",
    "ibm-granite/granite-4.0-350m",
    "ibm-granite/granite-4.0-350m-base",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "facebook/opt-125m",
    "facebook/opt-350m",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "tiiuae/Falcon3-1B-Base",
    "tiiuae/Falcon3-1B-Instruct",
    "allenai/OLMo-2-0425-1B",
    "allenai/OLMo-2-0425-1B-SFT",
    "allenai/OLMo-2-0425-1B-DPO",
    "allenai/OLMo-2-0425-1B-Instruct",
    "ibm-granite/granite-3.3-2b-instruct",
]

FIELDS = [
    "fullname", "eval_name", "Precision", "Type", "Architecture", "Model sha",
    "Average ⬆️", "#Params (B)", "IFEval", "BBH", "MATH Lvl 5", "GPQA",
    "MUSR", "MMLU-PRO", "Flagged", "Available on the hub", "Submission Date",
]

def main() -> None:
    out = Path("leaderboard-output")
    out.mkdir(parents=True, exist_ok=True)
    root = Path(snapshot_download(
        repo_id="open-llm-leaderboard/contents",
        repo_type="dataset",
        revision="refs/convert/parquet",
        allow_patterns=["default/train/*.parquet"],
    ))
    files = sorted(root.glob("default/train/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No converted parquet files under {root}")
    table = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    exact = table[table["fullname"].isin(CANDIDATES)].copy()
    existing = [field for field in FIELDS if field in exact.columns]
    exact = exact[existing].sort_values(["fullname", "Precision"], na_position="last")
    exact.to_csv(out / "leaderboard_candidates.csv", index=False)

    missing = [model for model in CANDIDATES if model not in set(exact["fullname"])]
    suggestions = {}
    lowered = table["fullname"].astype(str).str.lower()
    for model in missing:
        token = model.split("/")[-1].lower()
        matches = table[lowered.str.contains(token, regex=False, na=False)]["fullname"].drop_duplicates().head(20)
        suggestions[model] = matches.tolist()
    (out / "missing_and_suggestions.json").write_text(
        json.dumps({"missing": missing, "suggestions": suggestions}, indent=2),
        encoding="utf-8",
    )
    print(exact.to_string(index=False))
    print(json.dumps({"rows": len(exact), "missing": missing}, indent=2))

if __name__ == "__main__":
    main()
