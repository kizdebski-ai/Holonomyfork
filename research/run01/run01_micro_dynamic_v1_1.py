#!/usr/bin/env python3
"""RUN 01 Pμ dynamic/occupancy/Hankel extractor v1.1.

Compared with v1, every post-trained checkpoint is exercised through its own
chat template when one exists. The extractor requests thinking mode when the
model template supports it, records the chosen formatting path, and falls back
to a raw text instrument only when no compatible chat template exists.

This is an instrument, not a capability benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") & 0x7FFFFFFF


def format_user_prompt(tokenizer, text: str) -> tuple[str, str]:
    """Render a user turn through the native chat template when possible."""
    if not getattr(tokenizer, "chat_template", None):
        return text, "raw_no_chat_template"
    message_variants = [
        [{"role": "user", "content": text}],
        [{"role": "user", "content": [{"type": "text", "text": text}]}],
    ]
    attempts = [
        ("native_chat_thinking", {"enable_thinking": True}),
        ("native_chat", {}),
    ]
    errors: list[str] = []
    for messages in message_variants:
        for label, extra in attempts:
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **extra,
                )
                if isinstance(rendered, str) and rendered:
                    return rendered, label
            except Exception as exc:  # exact failure retained in fallback label
                errors.append(f"{label}:{type(exc).__name__}")
    return text, "raw_chat_template_failed:" + ",".join(errors[:4])


def random_projection(input_dim: int, output_dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    projection = torch.randn(input_dim, output_dim, generator=generator, dtype=torch.float32)
    projection /= math.sqrt(output_dim)
    return projection


def normalized_gram(x: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    array = np.asarray(x, dtype=np.float64)
    array = array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), eps)
    gram = array @ array.T
    return ((gram + gram.T) / 2).astype(np.float32)


def numerical_rank(matrix: np.ndarray, rtol: float = 1e-7, atol: float = 1e-9) -> int:
    singular = np.linalg.svd(np.asarray(matrix), compute_uv=False)
    if len(singular) == 0:
        return 0
    return int(np.sum(singular > max(atol, rtol * singular[0])))


def words_up_to(alphabet: Sequence[str], degree: int) -> list[tuple[str, ...]]:
    words: list[tuple[str, ...]] = [()]
    for length in range(1, degree + 1):
        words.extend(tuple(word) for word in itertools.product(alphabet, repeat=length))
    return words


def next_token_observables(logits: torch.Tensor) -> dict[str, float]:
    vector = logits[0, -1].float()
    log_probs = torch.log_softmax(vector, dim=-1)
    probs = log_probs.exp()
    entropy = float(-(probs * log_probs).sum())
    top = torch.topk(vector, k=min(2, vector.numel())).values
    return {
        "entropy": entropy,
        "normalized_entropy": entropy / max(math.log(vector.numel()), 1e-12),
        "top_logit_gap": float(top[0] - top[1]) if len(top) > 1 else 0.0,
        "argmax": int(torch.argmax(vector)),
    }


def find_hidden_states(output: Any) -> tuple[torch.Tensor, ...] | None:
    direct = getattr(output, "hidden_states", None)
    if direct is not None:
        return tuple(direct)
    for name in ("language_model_output", "text_model_output", "model_output", "decoder_output"):
        nested = getattr(output, name, None)
        if nested is not None and getattr(nested, "hidden_states", None) is not None:
            return tuple(nested.hidden_states)
    if isinstance(output, dict):
        for value in output.values():
            if hasattr(value, "hidden_states") and value.hidden_states is not None:
                return tuple(value.hidden_states)
    return None


def find_logits(output: Any) -> torch.Tensor | None:
    direct = getattr(output, "logits", None)
    if direct is not None:
        return direct
    for name in ("language_model_output", "text_model_output", "model_output"):
        nested = getattr(output, name, None)
        if nested is not None and getattr(nested, "logits", None) is not None:
            return nested.logits
    return None


def load_model_and_tokenizer(model_id: str, revision: str | None, cache_dir: str):
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=True,
        cache_dir=cache_dir,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=True,
        cache_dir=cache_dir,
    )
    errors: list[str] = []
    candidates: list[tuple[str, Any]] = [("AutoModelForCausalLM", AutoModelForCausalLM)]
    try:
        from transformers import AutoModelForImageTextToText
        candidates.append(("AutoModelForImageTextToText", AutoModelForImageTextToText))
    except Exception:
        pass
    candidates.append(("AutoModel", AutoModel))
    for label, cls in candidates:
        try:
            model = cls.from_pretrained(
                model_id,
                revision=revision,
                trust_remote_code=True,
                cache_dir=cache_dir,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            )
            model.eval()
            return config, tokenizer, model, label, errors
        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Unable to load model:\n" + "\n".join(errors))


def forward_text(model, tokenizer, text: str):
    formatted, prompt_mode = format_user_prompt(tokenizer, text)
    encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
    encoded = {key: value for key, value in encoded.items() if isinstance(value, torch.Tensor)}
    with torch.inference_mode():
        output = model(
            **encoded,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    hidden = find_hidden_states(output)
    logits = find_logits(output)
    if hidden is None:
        raise RuntimeError("Model did not expose hidden states")
    if logits is None:
        raise RuntimeError("Model did not expose logits")
    return encoded, output, hidden, logits, prompt_mode, formatted


def project_last_token(hidden_states: Sequence[torch.Tensor], projection_dim: int, seed: int) -> np.ndarray:
    last = []
    for tensor in hidden_states:
        value = tensor[0, -1].detach().cpu().float()
        projection = random_projection(value.numel(), projection_dim, seed + value.numel())
        last.append((value @ projection).numpy())
    return np.asarray(last, dtype=np.float32)


def prompt_atlas(model, tokenizer, prompts: Sequence[str], projection_dim: int, seed: int):
    prompt_records: list[dict[str, Any]] = []
    projected_states: list[np.ndarray] = []
    delta_energy: list[np.ndarray] = []
    for index, prompt in enumerate(prompts):
        encoded, _, hidden, logits, prompt_mode, formatted = forward_text(model, tokenizer, prompt)
        projected = project_last_token(hidden, projection_dim, seed + index * 1000)
        projected_states.append(projected)
        energy = np.linalg.norm(np.diff(projected, axis=0), axis=1)
        delta_energy.append(energy)
        prompt_records.append(
            {
                "prompt_id": index,
                "prompt": prompt,
                "prompt_mode": prompt_mode,
                "input_tokens": int(encoded["input_ids"].shape[-1]),
                "formatted_sha256": hashlib.sha256(formatted.encode()).hexdigest(),
                "layer_count": len(hidden) - 1,
                **next_token_observables(logits),
            }
        )
    minimum_layers = min(item.shape[0] for item in projected_states)
    states = np.stack([item[:minimum_layers] for item in projected_states])
    min_delta = min(item.shape[0] for item in delta_energy)
    energies = np.stack([item[:min_delta] for item in delta_energy])
    occupancy = energies.mean(axis=0)
    occupancy = occupancy / max(float(occupancy.sum()), 1e-15)
    mean_states = states.mean(axis=0)
    return prompt_records, states, occupancy.astype(np.float32), normalized_gram(mean_states)


def greedy_trajectory(model, tokenizer, prompt: str, steps: int, projection_dim: int, seed: int):
    formatted, prompt_mode = format_user_prompt(tokenizer, prompt)
    encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))
    trajectory: list[np.ndarray] = []
    token_records: list[dict[str, Any]] = []
    selected_depth_states: list[np.ndarray] = []
    generated: list[int] = []
    with torch.inference_mode():
        for step in range(steps):
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hidden = find_hidden_states(output)
            logits = find_logits(output)
            if hidden is None or logits is None:
                raise RuntimeError("trajectory output lacks hidden states or logits")
            final = hidden[-1][0, -1].detach().cpu().float()
            projection = random_projection(final.numel(), projection_dim, seed + final.numel())
            trajectory.append((final @ projection).numpy())
            depth_indices = sorted(
                set(round(fraction * (len(hidden) - 1)) for fraction in (0.0, 0.25, 0.5, 0.75, 1.0))
            )
            depth_projected = []
            for depth in depth_indices:
                value = hidden[depth][0, -1].detach().cpu().float()
                projection = random_projection(
                    value.numel(),
                    projection_dim,
                    seed + 10_000 + depth + value.numel(),
                )
                depth_projected.append((value @ projection).numpy())
            selected_depth_states.append(np.asarray(depth_projected, dtype=np.float32))
            observables = next_token_observables(logits)
            next_id = observables["argmax"]
            generated.append(next_id)
            token_records.append({"step": step, "token_id": next_id, **observables})
            next_tensor = torch.tensor([[next_id]], dtype=input_ids.dtype)
            input_ids = torch.cat([input_ids, next_tensor], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_tensor)], dim=1)
    trajectory_array = np.asarray(trajectory, dtype=np.float32)
    increments = np.diff(trajectory_array, axis=0)
    level1 = increments.sum(axis=0) if len(increments) else np.zeros(projection_dim)
    level2 = np.zeros((projection_dim, projection_dim), dtype=np.float64)
    for left in range(len(increments)):
        for right in range(left + 1):
            level2 += np.outer(increments[left], increments[right])
    return {
        "prompt_mode": prompt_mode,
        "input_tokens": int(encoded["input_ids"].shape[-1]),
        "formatted_sha256": hashlib.sha256(formatted.encode()).hexdigest(),
        "trajectory": trajectory_array,
        "temporal_gram": normalized_gram(trajectory_array),
        "selected_depth_states": np.asarray(selected_depth_states, dtype=np.float32),
        "signature_level1": level1.astype(np.float32),
        "signature_level2": level2.astype(np.float32),
        "token_records": token_records,
        "generated_ids": generated,
        "generated_text": tokenizer.decode(generated, skip_special_tokens=False),
    }


def behavioral_hankel(model, tokenizer, prefix: str, events: dict[str, str], max_degree: int):
    cache: dict[tuple[str, ...], float] = {}
    format_modes: dict[tuple[str, ...], str] = {}

    def series(word: tuple[str, ...]) -> float:
        if word not in cache:
            text = prefix + "".join(events[symbol] for symbol in word)
            _, _, _, logits, mode, _ = forward_text(model, tokenizer, text)
            cache[word] = next_token_observables(logits)["normalized_entropy"]
            format_modes[word] = mode
        return cache[word]

    profiles: list[dict[str, Any]] = []
    matrices: dict[str, np.ndarray] = {}
    singular_values: dict[str, np.ndarray] = {}
    alphabet = tuple(events)
    for degree in range(max_degree + 1):
        words = words_up_to(alphabet, degree)
        matrix = np.asarray(
            [[series(left + right) for right in words] for left in words],
            dtype=np.float64,
        )
        singular = np.linalg.svd(matrix, compute_uv=False)
        matrices[str(degree)] = matrix.astype(np.float32)
        singular_values[str(degree)] = singular.astype(np.float32)
        profiles.append(
            {
                "degree": degree,
                "word_count": len(words),
                "rank": numerical_rank(matrix),
                "singular_values": [float(value) for value in singular],
            }
        )
    return profiles, matrices, singular_values, cache, format_modes


def integrate_static(static_path: str | None, occupancy: np.ndarray):
    if not static_path:
        return None
    data = np.load(static_path, allow_pickle=False)
    representatives = data["representative"]
    input_action = data["input_action"]
    output_action = data["output_action"]
    layers = min(len(occupancy), representatives.shape[0])
    weights = occupancy[:layers]
    weights = weights / max(float(weights.sum()), 1e-15)
    return {
        "weighted_representative": np.einsum("l,lrab->rab", weights, representatives[:layers]).astype(np.float32),
        "weighted_input_action": np.einsum("l,lrab->rab", weights, input_action[:layers]).astype(np.float32),
        "weighted_output_action": np.einsum("l,lrab->rab", weights, output_action[:layers]).astype(np.float32),
        "weights": weights.astype(np.float32),
    }


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    started = time.time()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config, tokenizer, model, loader, load_errors = load_model_and_tokenizer(
        args.model_id,
        args.revision,
        args.cache_dir,
    )
    prompts = [
        "Continue the sequence carefully: 2, 4, 8, 16,",
        "Solve and verify: 37 + 58 =",
        "Plan before answering: choose the smaller of 19 and 23.",
        "Check the claim, then answer: all squares are nonnegative.",
    ]
    prompt_records, prompt_states, occupancy, depth_gram = prompt_atlas(
        model,
        tokenizer,
        prompts,
        args.projection_dim,
        stable_seed(args.model_id, "prompts-v1.1"),
    )
    trajectory = greedy_trajectory(
        model,
        tokenizer,
        "Solve 37 + 58. Think, verify, then give the answer.",
        args.generation_steps,
        args.projection_dim,
        stable_seed(args.model_id, "trajectory-v1.1"),
    )
    hankel_profile, hankel_matrices, hankel_singular, series_cache, hankel_modes = behavioral_hankel(
        model,
        tokenizer,
        "State:",
        {"observe": " observe", "act": " act"},
        args.hankel_degree,
    )
    static_integration = integrate_static(args.static_atlas, occupancy)
    arrays: dict[str, np.ndarray] = {
        "prompt_projected_states": prompt_states,
        "occupancy": occupancy,
        "prompt_depth_gram": depth_gram,
        "trajectory": trajectory["trajectory"],
        "trajectory_temporal_gram": trajectory["temporal_gram"],
        "trajectory_selected_depth_states": trajectory["selected_depth_states"],
        "signature_level1": trajectory["signature_level1"],
        "signature_level2": trajectory["signature_level2"],
    }
    for degree, matrix in hankel_matrices.items():
        arrays[f"hankel_{degree}"] = matrix
        arrays[f"hankel_singular_{degree}"] = hankel_singular[degree]
    if static_integration is not None:
        arrays.update({f"occupancy_{key}": value for key, value in static_integration.items()})
    np.savez_compressed(output / "dynamic_atlas.npz", **arrays)
    with (output / "prompt_records.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prompt_records[0]))
        writer.writeheader()
        writer.writerows(prompt_records)
    with (output / "trajectory_tokens.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trajectory["token_records"][0]))
        writer.writeheader()
        writer.writerows(trajectory["token_records"])
    summary = {
        "schema": "run01-pmicro-dynamic-v1.1-native-chat",
        "model_id": args.model_id,
        "revision": args.revision,
        "loader": loader,
        "loader_errors_before_success": load_errors,
        "config_class": type(config).__name__,
        "model_class": type(model).__name__,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "elapsed_seconds": time.time() - started,
        "prompt_records": prompt_records,
        "occupancy": [float(value) for value in occupancy],
        "trajectory": {
            "prompt_mode": trajectory["prompt_mode"],
            "input_tokens": trajectory["input_tokens"],
            "formatted_sha256": trajectory["formatted_sha256"],
            "generated_ids": trajectory["generated_ids"],
            "generated_text": trajectory["generated_text"],
            "token_records": trajectory["token_records"],
        },
        "behavioral_hankel": hankel_profile,
        "series_cache": {"/".join(word): value for word, value in series_cache.items()},
        "hankel_prompt_modes": {"/".join(word): mode for word, mode in hankel_modes.items()},
        "static_integration_available": static_integration is not None,
        "loss_ledger": {
            "prompt_states": "exact hidden states under native chat/thinking template when supported, followed by fixed random projection",
            "occupancy": "delta-energy occupancy on declared prompt instrument; not natural task distribution",
            "trajectory": "greedy finite autoregressive trajectory under declared template; not full policy support",
            "behavioral_hankel": "finite event alphabet and entropy observable; exact for declared finite table, incomplete behaviorally",
            "capability": "not measured or inferred",
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "README.md").write_text(
        f"# RUN01 Pμ dynamic atlas v1.1 — {args.model_id}\n\n"
        "Actual post-trained checkpoint execution through the native chat template when supported. "
        "No capability interpretation.\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--static-atlas")
    parser.add_argument("--projection-dim", type=int, default=24)
    parser.add_argument("--generation-steps", type=int, default=12)
    parser.add_argument("--hankel-degree", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
