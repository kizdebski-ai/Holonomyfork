#!/usr/bin/env python3
"""Collect one protocol-consistent Open LLM Leaderboard v2 row per model."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download


TASKS = {
    "ifeval_strict": ("leaderboard_ifeval", "prompt_level_strict_acc,none"),
    "bbh": ("leaderboard_bbh", "acc_norm,none"),
    "math_hard": ("leaderboard_math_hard", "exact_match,none"),
    "gpqa": ("leaderboard_gpqa", "acc_norm,none"),
    "mmlu_pro": ("leaderboard_mmlu_pro", "acc,none"),
    "musr": ("leaderboard_musr", "acc_norm,none"),
}


def latest_result_file(api: HfApi, model_id: str) -> str | None:
    directory = model_id
    try:
        entries = list(api.list_repo_tree(
            repo_id="open-llm-leaderboard/results",
            repo_type="dataset",
            path_in_repo=directory,
            recursive=False,
            expand=False,
        ))
    except Exception:
        return None
    candidates = sorted(
        entry.path for entry in entries
        if entry.path.rsplit("/", 1)[-1].startswith("results_")
        and entry.path.endswith(".json")
    )
    return candidates[-1] if candidates else None


def parse_result(payload: dict) -> dict[str, float | None]:
    results = payload.get("results", {})
    row: dict[str, float | None] = {}
    for label, (group, metric) in TASKS.items():
        value = results.get(group, {}).get(metric)
        row[label] = float(value) if isinstance(value, (int, float)) else None
    available = [value for value in row.values() if value is not None]
    row["ollv2_mean_available"] = float(np.mean(available)) if available else None
    row["ollv2_tasks_available"] = float(len(available))
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    models = json.loads(args.models_json.read_text())
    api = HfApi()
    rows: list[dict] = []
    for item in models:
        model_id = item["model_id"]
        result_file = latest_result_file(api, model_id)
        row = {
            "model_id": model_id,
            "slug": item.get("slug", model_id.replace("/", "__")),
            "cohort": item.get("cohort", "unknown"),
            "ollv2_result_file": result_file,
        }
        if result_file is None:
            row.update({name: None for name in TASKS})
            row["ollv2_mean_available"] = None
            row["ollv2_tasks_available"] = 0.0
            row["benchmark_status"] = "not_found"
        else:
            local = hf_hub_download(
                repo_id="open-llm-leaderboard/results",
                repo_type="dataset",
                filename=result_file,
                cache_dir=args.cache_dir,
            )
            payload = json.loads(Path(local).read_text())
            row.update(parse_result(payload))
            row["benchmark_status"] = (
                "complete" if int(row["ollv2_tasks_available"]) == len(TASKS)
                else "partial"
            )
        rows.append(row)
        print(model_id, row["benchmark_status"], row.get("ollv2_mean_available"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_id", "slug", "cohort", "benchmark_status", "ollv2_result_file",
        *TASKS.keys(), "ollv2_mean_available", "ollv2_tasks_available",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (args.output.with_suffix(".json")).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
