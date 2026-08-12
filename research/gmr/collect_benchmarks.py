#!/usr/bin/env python3
"""Collect structured public evaluation metadata for the GMR model panel.

Sources are kept raw and provenance-labelled. No attempt is made here to force
incomparable benchmark protocols into one score.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


DEFAULT_MODELS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "ibm-granite/granite-4.0-1b",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "facebook/opt-125m",
    "facebook/opt-350m",
    "EleutherAI/gpt-neo-125m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "openai-community/gpt2",
]


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if dataclasses.is_dataclass(value):
        return {k: jsonable(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if hasattr(value, "to_dict"):
        try:
            return jsonable(value.to_dict())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        return {
            str(k): jsonable(v)
            for k, v in vars(value).items()
            if not str(k).startswith("_")
        }
    return repr(value)


def leaderboard_results(api: HfApi, model_id: str, cache: Path) -> dict[str, Any]:
    try:
        entries = list(
            api.list_repo_tree(
                repo_id="open-llm-leaderboard/results",
                repo_type="dataset",
                path_in_repo=model_id,
                recursive=False,
            )
        )
        json_paths = sorted(
            entry.path for entry in entries
            if getattr(entry, "path", "").endswith(".json")
        )
        if not json_paths:
            return {"status": "not_found", "files": []}
        latest = json_paths[-1]
        local = hf_hub_download(
            repo_id="open-llm-leaderboard/results",
            repo_type="dataset",
            filename=latest,
            cache_dir=cache,
        )
        with open(local, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return {
            "status": "ok",
            "selected_file": latest,
            "all_files": json_paths,
            "payload": payload,
        }
    except Exception as exc:
        return {"status": "error", "error": repr(exc)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".benchmark-cache"))
    parser.add_argument("--models", nargs="*")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    models = args.models or DEFAULT_MODELS
    api = HfApi()
    index: list[dict[str, Any]] = []

    for model_id in models:
        print(model_id, flush=True)
        record: dict[str, Any] = {"model_id": model_id}
        try:
            info = api.model_info(model_id, expand=["evalResults"])
            record["model_info"] = {
                "id": info.id,
                "sha": info.sha,
                "created_at": info.created_at.isoformat() if info.created_at else None,
                "last_modified": info.last_modified.isoformat() if info.last_modified else None,
                "downloads": info.downloads,
                "likes": info.likes,
                "pipeline_tag": info.pipeline_tag,
                "library_name": info.library_name,
                "tags": info.tags,
                "safetensors": jsonable(info.safetensors),
                "eval_results": jsonable(getattr(info, "eval_results", None)),
                "card_data": jsonable(info.card_data),
            }
        except Exception as exc:
            record["model_info_error"] = repr(exc)
        record["open_llm_leaderboard"] = leaderboard_results(
            api, model_id, args.cache
        )
        slug = model_id.replace("/", "__")
        with (args.output / f"{slug}.json").open("w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        index.append({
            "model_id": model_id,
            "file": f"{slug}.json",
            "model_info_ok": "model_info" in record,
            "leaderboard_status": record["open_llm_leaderboard"].get("status"),
        })

    with (args.output / "index.json").open("w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
    print(json.dumps(index, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
