#!/usr/bin/env python3
"""RUN01 Pμ dynamic instrument v1.2.

Corrections over v1.1:
- shared projection basis per seed across prompts, layers, depths and trajectory;
- multiple projection seeds and two frozen prompt panels;
- basis-invariant prompt/depth kernels and explicit seed/panel stability;
- canonical Chen signatures (levels 1..3) for the greedy open trajectory;
- vector-observable behavioral Hankel plus a limited observable-augmentation audit;
- explicit HA-OFF status and expanded loss ledger.

This remains an instrumentation run. It does not measure capability.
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
    if not getattr(tokenizer, "chat_template", None):
        return text, "raw_no_chat_template"
    message_variants = [
        [{"role": "user", "content": text}],
        [{"role": "user", "content": [{"type": "text", "text": text}]}],
    ]
    attempts = [("native_chat_thinking", {"enable_thinking": True}), ("native_chat", {})]
    errors: list[str] = []
    for messages in message_variants:
        for label, extra in attempts:
            try:
                rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
                if isinstance(rendered, str) and rendered:
                    return rendered, label
            except Exception as exc:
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


def centered_kernel_alignment(first: np.ndarray, second: np.ndarray, eps: float = 1e-15) -> float:
    a = np.asarray(first, dtype=np.float64); b = np.asarray(second, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("kernel shapes differ")
    n = a.shape[0]; h = np.eye(n) - np.ones((n, n)) / n
    ac = h @ a @ h; bc = h @ b @ h
    return float(np.vdot(ac, bc).real / max(float(np.linalg.norm(ac) * np.linalg.norm(bc)), eps))


def total_variation(left: np.ndarray, right: np.ndarray) -> float:
    return 0.5 * float(np.abs(np.asarray(left) - np.asarray(right)).sum())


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
    vector = logits[0, -1].float(); log_probs = torch.log_softmax(vector, dim=-1); probs = log_probs.exp()
    entropy = float(-(probs * log_probs).sum()); top = torch.topk(vector, k=min(2, vector.numel())).values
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
    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=True, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True, cache_dir=cache_dir)
    errors: list[str] = []; candidates: list[tuple[str, Any]] = [("AutoModelForCausalLM", AutoModelForCausalLM)]
    try:
        from transformers import AutoModelForImageTextToText
        candidates.append(("AutoModelForImageTextToText", AutoModelForImageTextToText))
    except Exception:
        pass
    candidates.append(("AutoModel", AutoModel))
    for label, cls in candidates:
        try:
            model = cls.from_pretrained(model_id, revision=revision, trust_remote_code=True, cache_dir=cache_dir,
                                        dtype=torch.float32, low_cpu_mem_usage=True, attn_implementation="eager")
            model.eval(); return config, tokenizer, model, label, errors
        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Unable to load model:\n" + "\n".join(errors))


def forward_text(model, tokenizer, text: str):
    formatted, prompt_mode = format_user_prompt(tokenizer, text)
    encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
    encoded = {key: value for key, value in encoded.items() if isinstance(value, torch.Tensor)}
    with torch.inference_mode():
        output = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
    hidden = find_hidden_states(output); logits = find_logits(output)
    if hidden is None or logits is None:
        raise RuntimeError("Model did not expose hidden states/logits")
    return encoded, hidden, logits, prompt_mode, formatted


def projection_bank(model_id: str, hidden_dim: int, output_dim: int, projection_seeds: int) -> list[torch.Tensor]:
    return [random_projection(hidden_dim, output_dim, stable_seed(model_id, "shared-projection-v1.2", i, hidden_dim))
            for i in range(projection_seeds)]


def project_hidden_stack(hidden_states: Sequence[torch.Tensor], projections: Sequence[torch.Tensor]) -> np.ndarray:
    exact = [tensor[0, -1].detach().cpu().float() for tensor in hidden_states]
    return np.asarray([[(value @ projection).numpy() for value in exact] for projection in projections], dtype=np.float32)


def occupancy_from_states(states: np.ndarray) -> np.ndarray:
    energy = np.linalg.norm(np.diff(np.asarray(states), axis=0), axis=1)
    return (energy / max(float(energy.sum()), 1e-15)).astype(np.float32)


def prompt_atlas(model, tokenizer, panels: dict[str, Sequence[str]], projection_dim: int,
                 projection_seeds: int, model_id: str):
    records: list[dict[str, Any]] = []; all_states: list[np.ndarray] = []; panel_labels: list[str] = []
    projections: list[torch.Tensor] | None = None
    for panel, prompts in panels.items():
        for prompt in prompts:
            encoded, hidden, logits, mode, formatted = forward_text(model, tokenizer, prompt)
            if projections is None:
                projections = projection_bank(model_id, int(hidden[0].shape[-1]), projection_dim, projection_seeds)
            states = project_hidden_stack(hidden, projections); all_states.append(states); panel_labels.append(panel)
            records.append({"prompt_id": len(records), "panel": panel, "prompt": prompt, "prompt_mode": mode,
                            "input_tokens": int(encoded["input_ids"].shape[-1]),
                            "formatted_sha256": hashlib.sha256(formatted.encode()).hexdigest(),
                            "layer_count": len(hidden)-1, **next_token_observables(logits)})
    assert projections is not None
    min_layers = min(item.shape[1] for item in all_states)
    states = np.stack([item[:, :min_layers] for item in all_states], axis=1)
    occupancy = np.asarray([[occupancy_from_states(states[s,p]) for p in range(states.shape[1])]
                            for s in range(states.shape[0])], dtype=np.float32)
    kernels = np.asarray([[normalized_gram(states[s,p]) for p in range(states.shape[1])]
                          for s in range(states.shape[0])], dtype=np.float32)
    labels = np.asarray(panel_labels); panel_names = list(panels)
    panel_occupancy = np.asarray([[occupancy[s, labels == panel].mean(axis=0) for panel in panel_names]
                                  for s in range(projection_seeds)], dtype=np.float32)
    panel_kernels = np.asarray([[kernels[s, labels == panel].mean(axis=0) for panel in panel_names]
                                for s in range(projection_seeds)], dtype=np.float32)
    seed_occ_tv=[]; seed_kernel_cka=[]
    for s1 in range(projection_seeds):
        for s2 in range(s1+1, projection_seeds):
            seed_occ_tv.append(float(np.mean([total_variation(occupancy[s1,p], occupancy[s2,p]) for p in range(states.shape[1])])))
            seed_kernel_cka.append(float(np.mean([centered_kernel_alignment(kernels[s1,p], kernels[s2,p]) for p in range(states.shape[1])])))
    stability={
        "seed_occupancy_pairwise_tv_mean": float(np.mean(seed_occ_tv)) if seed_occ_tv else 0.0,
        "seed_occupancy_pairwise_tv_max": float(np.max(seed_occ_tv)) if seed_occ_tv else 0.0,
        "seed_prompt_kernel_cka_mean": float(np.mean(seed_kernel_cka)) if seed_kernel_cka else 1.0,
        "seed_prompt_kernel_cka_min": float(np.min(seed_kernel_cka)) if seed_kernel_cka else 1.0,
        "panel_occupancy_tv": total_variation(panel_occupancy.mean(axis=0)[0], panel_occupancy.mean(axis=0)[1]),
        "panel_prompt_kernel_cka": centered_kernel_alignment(panel_kernels.mean(axis=0)[0], panel_kernels.mean(axis=0)[1]),
    }
    return records, states, occupancy, kernels, panel_occupancy, panel_kernels, stability, projections


def tensor_outer(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.tensordot(left, right, axes=0)


def segment_signature(increment: np.ndarray, order: int) -> list[np.ndarray | float]:
    from math import factorial
    dx=np.asarray(increment,dtype=np.float64); levels:[np.ndarray|float]=[1.0]; current:np.ndarray|float=1.0
    for level in range(1,order+1):
        current=tensor_outer(current,dx) if level>1 else dx.copy(); levels.append(np.asarray(current)/factorial(level))
    return levels


def chen_product(left: Sequence[np.ndarray|float], right: Sequence[np.ndarray|float], order: int) -> list[np.ndarray|float]:
    output:[np.ndarray|float]=[1.0]
    for level in range(1,order+1):
        value=None
        for split in range(level+1):
            a=left[split]; b=right[level-split]
            term=np.asarray(b) if split==0 else np.asarray(a) if level-split==0 else tensor_outer(np.asarray(a),np.asarray(b))
            value=np.asarray(term,dtype=np.float64) if value is None else value+term
        assert value is not None; output.append(value)
    return output


def path_signature(points: np.ndarray, order: int=3) -> list[np.ndarray|float]:
    x=np.asarray(points,dtype=np.float64)
    if x.ndim!=2 or len(x)<2: raise ValueError("points must have shape [n>=2,dimension]")
    d=x.shape[1]; signature:[np.ndarray|float]=[1.0]+[np.zeros((d,)*level,dtype=np.float64) for level in range(1,order+1)]
    for increment in np.diff(x,axis=0): signature=chen_product(signature,segment_signature(increment,order),order)
    return signature


def greedy_trajectory(model, tokenizer, prompt: str, steps: int, projections: Sequence[torch.Tensor]):
    formatted,prompt_mode=format_user_prompt(tokenizer,prompt); encoded=tokenizer(formatted,return_tensors="pt",add_special_tokens=False)
    input_ids=encoded["input_ids"]; attention_mask=encoded.get("attention_mask",torch.ones_like(input_ids))
    trajectories=[[] for _ in projections]; selected_depth=[[] for _ in projections]; depth_indices=None
    token_records=[]; generated=[]
    with torch.inference_mode():
        for step in range(steps):
            output=model(input_ids=input_ids,attention_mask=attention_mask,output_hidden_states=True,use_cache=False,return_dict=True)
            hidden=find_hidden_states(output); logits=find_logits(output)
            if hidden is None or logits is None: raise RuntimeError("trajectory output lacks hidden states/logits")
            if depth_indices is None:
                depth_indices=sorted(set(round(f*(len(hidden)-1)) for f in (0.0,0.25,0.5,0.75,1.0)))
            exact_final=hidden[-1][0,-1].detach().cpu().float(); exact_depth=[hidden[d][0,-1].detach().cpu().float() for d in depth_indices]
            for s,projection in enumerate(projections):
                trajectories[s].append((exact_final@projection).numpy())
                selected_depth[s].append(np.asarray([(value@projection).numpy() for value in exact_depth],dtype=np.float32))
            observables=next_token_observables(logits); next_id=observables["argmax"]; generated.append(next_id)
            token_records.append({"step":step,"token_id":next_id,**observables})
            next_tensor=torch.tensor([[next_id]],dtype=input_ids.dtype); input_ids=torch.cat([input_ids,next_tensor],dim=1)
            attention_mask=torch.cat([attention_mask,torch.ones_like(next_tensor)],dim=1)
    trajectory=np.asarray(trajectories,dtype=np.float32); depth_states=np.asarray(selected_depth,dtype=np.float32)
    temporal_kernels=np.asarray([normalized_gram(item) for item in trajectory],dtype=np.float32)
    depth_temporal=np.asarray([[normalized_gram(depth_states[s,:,d]) for d in range(depth_states.shape[2])]
                               for s in range(depth_states.shape[0])],dtype=np.float32)
    signatures=[path_signature(item,3) for item in trajectory]
    arrays={"trajectory_seeded":trajectory,"trajectory_temporal_kernel_seeded":temporal_kernels,
            "trajectory_selected_depth_seeded":depth_states,"trajectory_depth_temporal_kernel_seeded":depth_temporal,
            "signature_level1_seeded":np.asarray([sig[1] for sig in signatures],dtype=np.float32),
            "signature_level2_seeded":np.asarray([sig[2] for sig in signatures],dtype=np.float32),
            "signature_level3_seeded":np.asarray([sig[3] for sig in signatures],dtype=np.float32),
            "trajectory_depth_indices":np.asarray(depth_indices,dtype=np.int32)}
    ckas=[centered_kernel_alignment(temporal_kernels[a],temporal_kernels[b]) for a in range(len(projections)) for b in range(a+1,len(projections))]
    metadata={"prompt_mode":prompt_mode,"input_tokens":int(encoded["input_ids"].shape[-1]),
              "formatted_sha256":hashlib.sha256(formatted.encode()).hexdigest(),"generated_ids":generated,
              "generated_text":tokenizer.decode(generated,skip_special_tokens=False),"token_records":token_records,
              "depth_indices":depth_indices,"seed_trajectory_kernel_cka_mean":float(np.mean(ckas)) if ckas else 1.0,
              "seed_trajectory_kernel_cka_min":float(np.min(ckas)) if ckas else 1.0}
    return arrays,metadata


def behavioral_hankel(model,tokenizer,prefix:str,events:dict[str,str],max_degree:int):
    cache={}; modes={}
    def series(word):
        if word not in cache:
            _,hidden,logits,mode,_=forward_text(model,tokenizer,prefix+"".join(events[s] for s in word)); obs=next_token_observables(logits)
            final=hidden[-1][0,-1].detach().cpu().float(); initial=hidden[0][0,-1].detach().cpu().float(); mid=hidden[len(hidden)//2][0,-1].detach().cpu().float()
            cache[word]={"normalized_entropy":float(obs["normalized_entropy"]),
                         "top_logit_gap_log1p":float(math.log1p(max(obs["top_logit_gap"],0.0))),
                         "final_state_log_norm":float(math.log(max(float(torch.linalg.vector_norm(final)),1e-12))),
                         "depth_delta_log_norm":float(math.log(max(float(torch.linalg.vector_norm(final-initial)),1e-12))),
                         "mid_to_final_log_norm":float(math.log(max(float(torch.linalg.vector_norm(final-mid)),1e-12)))}; modes[word]=mode
        return cache[word]
    profiles=[]; arrays={}; alphabet=tuple(events); observable_names=None
    for degree in range(max_degree+1):
        words=words_up_to(alphabet,degree); series(words[0]+words[0]); observable_names=observable_names or list(cache[words[0]+words[0]])
        matrices={}
        for observable in observable_names:
            matrix=np.asarray([[series(l+r)[observable] for r in words] for l in words],dtype=np.float64); matrices[observable]=matrix
            arrays[f"hankel_{degree}__{observable}"]=matrix.astype(np.float32)
            arrays[f"hankel_singular_{degree}__{observable}"]=np.linalg.svd(matrix,compute_uv=False).astype(np.float32)
        block=np.concatenate([matrices[name] for name in observable_names],axis=0); block_singular=np.linalg.svd(block,compute_uv=False)
        arrays[f"hankel_{degree}__block_observables"]=block.astype(np.float32); arrays[f"hankel_singular_{degree}__block_observables"]=block_singular.astype(np.float32)
        entropy=matrices["normalized_entropy"]
        profiles.append({"degree":degree,"word_count":len(words),"entropy_rank":numerical_rank(entropy),
                         "block_observable_rank":numerical_rank(block),
                         "entropy_singular_values":[float(v) for v in np.linalg.svd(entropy,compute_uv=False)],
                         "block_observable_singular_values":[float(v) for v in block_singular]})
    return profiles,arrays,cache,modes,observable_names or []


def integrate_static(static_path:str|None,occupancy:np.ndarray):
    if not static_path:return None
    data=np.load(static_path,allow_pickle=False); representatives=data["representative"]; input_action=data["input_action"]; output_action=data["output_action"]
    layers=min(len(occupancy),representatives.shape[0]); weights=occupancy[:layers]; weights=weights/max(float(weights.sum()),1e-15)
    return {"weighted_representative":np.einsum("l,lrab->rab",weights,representatives[:layers]).astype(np.float32),
            "weighted_input_action":np.einsum("l,lrab->rab",weights,input_action[:layers]).astype(np.float32),
            "weighted_output_action":np.einsum("l,lrab->rab",weights,output_action[:layers]).astype(np.float32),
            "weights":weights.astype(np.float32)}


def run(args:argparse.Namespace)->None:
    torch.set_num_threads(args.threads); started=time.time(); output=Path(args.output_dir); output.mkdir(parents=True,exist_ok=True)
    config,tokenizer,model,loader,load_errors=load_model_and_tokenizer(args.model_id,args.revision,args.cache_dir)
    panels={"A":["Continue the sequence carefully: 2, 4, 8, 16,","Solve and verify: 37 + 58 =","Plan before answering: choose the smaller of 19 and 23.","Check the claim, then answer: all squares are nonnegative."],
            "B":["Continue the sequence carefully: 3, 6, 12, 24,","Solve and verify: 46 + 29 =","Plan before answering: choose the larger of 17 and 12.","Check the claim, then answer: every even integer is divisible by two."]}
    records,states,occupancy,kernels,panel_occupancy,panel_kernels,prompt_stability,projections=prompt_atlas(model,tokenizer,panels,args.projection_dim,args.projection_seeds,args.model_id)
    trajectory_arrays,trajectory_meta=greedy_trajectory(model,tokenizer,"Solve 37 + 58. Think, verify, then give the answer.",args.generation_steps,projections)
    hankel_profile,hankel_arrays,series_cache,hankel_modes,observable_names=behavioral_hankel(model,tokenizer,"State:",{"observe":" observe","act":" act"},args.hankel_degree)
    mean_occupancy=occupancy.mean(axis=(0,1)); static_integration=integrate_static(args.static_atlas,mean_occupancy)
    arrays={"prompt_projected_states_seeded":states,"prompt_occupancy_seeded":occupancy,"prompt_depth_kernel_seeded":kernels,
            "panel_occupancy_seeded":panel_occupancy,"panel_depth_kernel_seeded":panel_kernels,"occupancy_mean":mean_occupancy.astype(np.float32),
            **trajectory_arrays,**hankel_arrays}
    if static_integration is not None: arrays.update({f"occupancy_{k}":v for k,v in static_integration.items()})
    np.savez_compressed(output/"dynamic_atlas_v1_2.npz",**arrays)
    with (output/"prompt_records_v1_2.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    with (output/"trajectory_tokens_v1_2.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(trajectory_meta["token_records"][0])); writer.writeheader(); writer.writerows(trajectory_meta["token_records"])
    summary={"schema":"run01-pmicro-dynamic-v1.2-shared-projection-chen","model_id":args.model_id,"revision":args.revision,
             "loader":loader,"loader_errors_before_success":load_errors,"config_class":type(config).__name__,"model_class":type(model).__name__,
             "parameter_count":int(sum(p.numel() for p in model.parameters())),"elapsed_seconds":time.time()-started,
             "projection_dim":args.projection_dim,"projection_seeds":args.projection_seeds,"prompt_panels":panels,"prompt_records":records,
             "prompt_stability":prompt_stability,"occupancy_mean":[float(v) for v in mean_occupancy],"trajectory":trajectory_meta,
             "behavioral_hankel":hankel_profile,"hankel_observables":observable_names,
             "series_cache":{"/".join(word):values for word,values in series_cache.items()},
             "hankel_prompt_modes":{"/".join(word):mode for word,mode in hankel_modes.items()},
             "static_integration_available":static_integration is not None,"ha_enabled":False,
             "loss_ledger":{"prompt_states":"exact hidden states for frozen two-panel native-chat instrument, followed by three declared shared random projections",
             "projection":"controlled lossy projection; seed stability measured, source hidden states not retained",
             "occupancy":"depth-delta energy under frozen prompt panels; not a natural task distribution",
             "trajectory":"single finite greedy autoregressive trajectory; open path only, not policy support and not holonomy",
             "sequential_gmr":"canonical Chen signature levels 1..3 in projected coordinates; invariant contractions used cross-model",
             "behavioral_hankel":"finite two-symbol event alphabet and five declared observables; incomplete state realization",
             "state_augmentation":"observable augmentation only; cache/memory-state augmentation not tested",
             "holonomy":"OFF by contract; no loop transport claim","capability":"not measured or inferred"}}
    (output/"summary_v1_2.json").write_text(json.dumps(summary,indent=2))
    (output/"README_v1_2.md").write_text(f"# RUN01 Pμ dynamic atlas v1.2 — {args.model_id}\n\nShared multi-seed projection, two frozen prompt panels, canonical Chen signatures, and vector-observable Hankel. HA is OFF. No capability interpretation.\n")


def self_test()->None:
    x=np.asarray([[0.,0.],[1.,0.],[1.,1.]]); refined=np.asarray([[0.,0.],[.5,0.],[1.,0.],[1.,.5],[1.,1.]])
    a=path_signature(x,3); b=path_signature(refined,3)
    assert max(float(np.max(np.abs(np.asarray(u)-np.asarray(v)))) for u,v in zip(a[1:],b[1:]))<1e-12
    k=normalized_gram(np.eye(4)); assert abs(centered_kernel_alignment(k,k)-1.)<1e-12
    print(json.dumps({"self_test":"ok","signature_refinement":True}))


def parse_args()->argparse.Namespace:
    parser=argparse.ArgumentParser(); parser.add_argument("--model-id"); parser.add_argument("--revision"); parser.add_argument("--output-dir"); parser.add_argument("--cache-dir"); parser.add_argument("--static-atlas")
    parser.add_argument("--projection-dim",type=int,default=24); parser.add_argument("--projection-seeds",type=int,default=3); parser.add_argument("--generation-steps",type=int,default=12); parser.add_argument("--hankel-degree",type=int,default=2); parser.add_argument("--threads",type=int,default=4); parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if not args.self_test and (not args.model_id or not args.output_dir or not args.cache_dir): parser.error("--model-id, --output-dir and --cache-dir required")
    return args


if __name__=="__main__":
    args=parse_args(); self_test() if args.self_test else run(args)
