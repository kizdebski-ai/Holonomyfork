#!/usr/bin/env python3
"""Checkpoint-only GMR-v0.2 pilot for Llama/Qwen/Gemma-style decoders.

Builds the typed adjacent-layer OV path Gram matrix M and compares it with an
orbit-null reference R that preserves each head's local orthogonal-conjugacy
class while randomising relative alignment. No inference, tokenizer, prompts,
gradients, or training data are used.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


@dataclass(frozen=True)
class Architecture:
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    @property
    def q_per_kv(self) -> int:
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("query heads must be divisible by KV heads")
        return self.num_attention_heads // self.num_key_value_heads


@dataclass
class Factors:
    O: torch.Tensor
    V: torch.Tensor


class TensorStore:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.weight_map: dict[str, str] = {}
        indices = sorted(model_dir.glob("*.safetensors.index.json"))
        if indices:
            self.weight_map = json.loads(indices[0].read_text())["weight_map"]
        else:
            files = sorted(model_dir.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"No safetensors in {model_dir}")
            for file in files:
                with safe_open(file, framework="pt", device="cpu") as f:
                    for key in f.keys():
                        self.weight_map[key] = file.name

    def keys(self) -> Iterable[str]:
        return self.weight_map.keys()

    def get(self, key: str) -> torch.Tensor:
        file = self.model_dir / self.weight_map[key]
        with safe_open(file, framework="pt", device="cpu") as f:
            return f.get_tensor(key).float().contiguous()


def architecture(model_dir: Path) -> Architecture:
    cfg = json.loads((model_dir / "config.json").read_text())
    d = int(cfg["hidden_size"])
    h = int(cfg["num_attention_heads"])
    kv = int(cfg.get("num_key_value_heads", h))
    r = int(cfg.get("head_dim", d // h))
    return Architecture(
        str(cfg.get("model_type", "unknown")), d,
        int(cfg["num_hidden_layers"]), h, kv, r,
    )


def attention_keys(store: TensorStore, layer: int) -> tuple[str, str]:
    pairs = [
        (f"model.layers.{layer}.self_attn.v_proj.weight",
         f"model.layers.{layer}.self_attn.o_proj.weight"),
        (f"transformer.h.{layer}.attn.v_proj.weight",
         f"transformer.h.{layer}.attn.o_proj.weight"),
    ]
    keys = set(store.keys())
    for pair in pairs:
        if pair[0] in keys and pair[1] in keys:
            return pair
    vs = [k for k in keys if f".{layer}." in k and k.endswith("v_proj.weight")]
    os_ = [k for k in keys if f".{layer}." in k and k.endswith("o_proj.weight")]
    if len(vs) == len(os_) == 1:
        return vs[0], os_[0]
    raise KeyError(f"Cannot resolve V/O layer {layer}: {vs[:4]} {os_[:4]}")


def load_factors(store: TensorStore, arch: Architecture, layer: int) -> Factors:
    vk, ok = attention_keys(store, layer)
    vw, ow = store.get(vk), store.get(ok)
    d, h, kv, r, group = (
        arch.hidden_size, arch.num_attention_heads,
        arch.num_key_value_heads, arch.head_dim, arch.q_per_kv,
    )
    if tuple(vw.shape) != (kv * r, d):
        raise ValueError(f"{vk} shape={tuple(vw.shape)}, expected={(kv*r,d)}")
    if tuple(ow.shape) != (d, h * r):
        raise ValueError(f"{ok} shape={tuple(ow.shape)}, expected={(d,h*r)}")
    V = torch.stack([vw[(q // group) * r:(q // group + 1) * r] for q in range(h)])
    O = torch.stack([ow[:, q * r:(q + 1) * r] for q in range(h)])
    return Factors(O.contiguous(), V.contiguous())


def probe(d: int, s: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(d, s, generator=g) / math.sqrt(s)


def path_labels(h: int) -> list[str]:
    out = []
    for j in range(h + 1):
        for i in range(h + 1):
            if i == j == 0: out.append("I")
            elif j == 0: out.append(f"L{i}")
            elif i == 0: out.append(f"R{j}")
            else: out.append(f"R{j}∘L{i}")
    return out


def path_features(left: Factors, right: Factors, T: torch.Tensor) -> torch.Tensor:
    h, d, _ = left.O.shape
    Xh = torch.einsum("hdr,hrs->hds", left.O,
                      torch.einsum("hrd,ds->hrs", left.V, T))
    X = torch.empty(h + 1, d, T.shape[1])
    X[0], X[1:] = T, Xh
    Yh = torch.einsum("hdr,hirs->hids", right.O,
                      torch.einsum("hrd,ids->hirs", right.V, X))
    Y = torch.empty(h + 1, h + 1, d, T.shape[1])
    Y[0], Y[1:] = X, Yh
    return Y.reshape((h + 1) ** 2, -1).contiguous()


def gram(F: torch.Tensor, d: int) -> np.ndarray:
    M = (F @ F.T / d).double().numpy()
    return (M + M.T) / 2


def conjugate(f: Factors, g: torch.Generator, reflections: int) -> Factors:
    O, V = f.O.clone(), f.V.clone()
    h, d, _ = O.shape
    for head in range(h):
        U = torch.randn(reflections, d, generator=g)
        U /= torch.linalg.vector_norm(U, dim=1, keepdim=True).clamp_min(1e-12)
        for u in U:
            O[head] -= 2 * torch.outer(u, O[head].T @ u)
            V[head] -= 2 * torch.outer(V[head] @ u, u)
    return Factors(O, V)


def orbit_reference(left: Factors, right: Factors, T: torch.Tensor, d: int,
                    samples: int, reflections: int, seed: int) -> np.ndarray:
    accum = None
    for n in range(samples):
        g = torch.Generator().manual_seed(seed + 104729 * (n + 1))
        L, R = conjugate(left, g, reflections), conjugate(right, g, reflections)
        Mn = gram(path_features(L, R, T), d)
        accum = Mn if accum is None else accum + Mn
        del L, R, Mn
        gc.collect()
    out = accum / samples
    return (out + out.T) / 2


def generalized(M: np.ndarray, R: np.ndarray, tol=1e-8, ridge=1e-9):
    n = len(M)
    diag = np.diag(R)
    floor = max(float(np.median(diag[diag > 0])) * 1e-12, 1e-14)
    D = np.diag(1 / np.sqrt(np.maximum(diag, floor)))
    Mp, Rp = D @ M @ D, D @ R @ D
    Rp = (Rp + Rp.T) / 2 + ridge * np.eye(n)
    re, rv = np.linalg.eigh(Rp)
    keep = re > tol * max(float(re[-1]), 1e-30)
    W = rv[:, keep] / np.sqrt(re[keep])[None, :]
    C = W.T @ ((Mp + Mp.T) / 2) @ W
    lam, z = np.linalg.eigh((C + C.T) / 2)
    lam = np.maximum(lam, 0)
    vec = D @ W @ z
    vec /= np.linalg.norm(vec, axis=0, keepdims=True).clip(min=1e-30)
    return lam, vec, int(keep.sum()), float(re[keep].max() / re[keep].min())


def metrics(lam: np.ndarray) -> dict[str, float]:
    v = np.clip(lam, 1e-12, None); logs = np.log(v)
    out = {
        "lambda_min": float(v.min()), "lambda_median": float(np.median(v)),
        "lambda_mean": float(v.mean()), "lambda_max": float(v.max()),
        "log_lambda_mean": float(logs.mean()),
        "log_lambda_std": float(logs.std()),
        "relational_deviation_rms": float(np.sqrt(np.mean(logs ** 2))),
        "fraction_below_0_25": float(np.mean(v < .25)),
        "fraction_below_0_50": float(np.mean(v < .50)),
        "fraction_above_2": float(np.mean(v > 2)),
        "fraction_above_4": float(np.mean(v > 4)),
    }
    for q in [.01, .05, .10, .25, .50, .75, .90, .95, .99]:
        out[f"lambda_q{int(q*100):02d}"] = float(np.quantile(v, q))
    return out


def relation_summary(lam, vec, labels, n=5, terms=14):
    result = []
    for k in range(min(n, len(lam))):
        order = np.argsort(np.abs(vec[:, k]))[::-1][:terms]
        result.append({"lambda": float(lam[k]), "terms": [
            {"path": labels[int(i)], "coefficient": float(vec[int(i), k])}
            for i in order]})
    return result


def choose_windows(layers: int, count: int) -> list[int]:
    return sorted(set(int(round(x)) for x in
                      np.linspace(0, layers - 2, min(count, layers - 1))))


def self_test():
    torch.manual_seed(4); d, h, r, s = 24, 3, 4, 2
    L = Factors(torch.randn(h,d,r), torch.randn(h,r,d))
    R = Factors(torch.randn(h,d,r), torch.randn(h,r,d))
    T = probe(d,s,99); F = path_features(L,R,T)
    assert F.shape == ((h+1)**2, d*s)
    direct=[]; BL=[torch.eye(d)]+[L.O[i]@L.V[i] for i in range(h)]
    BR=[torch.eye(d)]+[R.O[i]@R.V[i] for i in range(h)]
    for j in range(h+1):
        for i in range(h+1): direct.append((BR[j]@BL[i]@T).reshape(-1))
    assert torch.allclose(F, torch.stack(direct), atol=2e-4, rtol=2e-4)
    M=gram(F,d); assert np.linalg.eigvalsh(M).min() > -1e-5
    g=torch.Generator().manual_seed(3); C=conjugate(L,g,4)
    assert torch.allclose(torch.linalg.svdvals(L.O[0]@L.V[0]),
                          torch.linalg.svdvals(C.O[0]@C.V[0]), atol=1e-3,rtol=1e-3)
    print("self-test passed")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--model-id",default="Qwen/Qwen3-0.6B")
    p.add_argument("--revision",default="main"); p.add_argument("--out",type=Path,default=Path("gmr-output"))
    p.add_argument("--cache",type=Path,default=Path(".gmr-cache")); p.add_argument("--windows",type=int,default=3)
    p.add_argument("--probe-dim",type=int,default=2); p.add_argument("--probe-seeds",type=int,default=2)
    p.add_argument("--null-samples",type=int,default=4); p.add_argument("--reflections",type=int,default=8)
    p.add_argument("--seed",type=int,default=20260812); p.add_argument("--local",type=Path)
    p.add_argument("--self-test",action="store_true"); a=p.parse_args()
    torch.set_grad_enabled(False); torch.set_num_threads(min(os.cpu_count() or 1,4))
    if a.self_test: self_test(); return
    a.out.mkdir(parents=True,exist_ok=True); a.cache.mkdir(parents=True,exist_ok=True)
    root = a.local or Path(snapshot_download(a.model_id, revision=a.revision, cache_dir=a.cache,
        allow_patterns=["config.json","*.safetensors","*.safetensors.index.json"]))
    arch=architecture(root); store=TensorStore(root); windows=choose_windows(arch.num_hidden_layers,a.windows)
    labels=path_labels(arch.num_attention_heads); rows=[]; full=[]; started=time.time()
    meta={"system":"GMR-v0.2 typed adjacent-layer OV paths","model_id":a.model_id,
          "revision":a.revision,"architecture":asdict(arch),"windows":windows,
          "probe_dim":a.probe_dim,"probe_seeds":a.probe_seeds,
          "null_samples":a.null_samples,"reflections":a.reflections,"seed":a.seed,
          "notes":"Finite Householder orbit-null; no inference. GQA V factors are shared across query heads."}
    (a.out/"metadata.json").write_text(json.dumps(meta,indent=2))
    for l in windows:
        print(f"layers {l}->{l+1}",flush=True); L=load_factors(store,arch,l); Rf=load_factors(store,arch,l+1)
        for ps in range(a.probe_seeds):
            t=time.time(); seed=a.seed+10007*l+1000003*ps; T=probe(arch.hidden_size,a.probe_dim,seed)
            M=gram(path_features(L,Rf,T),arch.hidden_size)
            Null=orbit_reference(L,Rf,T,arch.hidden_size,a.null_samples,a.reflections,seed+99991)
            lam,vec,rank,cond=generalized(M,Null); met=metrics(lam)
            record={"model_id":a.model_id,"left_layer":l,"right_layer":l+1,"probe_seed":seed,
                    "path_count":len(labels),"reference_rank":rank,"reference_condition":cond,
                    "elapsed_seconds":time.time()-t,**met}
            rows.append(record); full.append({**record,"eigenvalues":lam.tolist(),
                "smallest_relations":relation_summary(lam,vec,labels)})
            print(f"  probe {ps}: q05={met['lambda_q05']:.4g} median={met['lambda_median']:.4g} q95={met['lambda_q95']:.4g}",flush=True)
            np.savez_compressed(a.out/f"layers_{l:02d}_{l+1:02d}_probe_{ps}.npz",M=M,R=Null,
                                eigenvalues=lam,eigenvectors=vec[:,:min(16,vec.shape[1])],labels=np.array(labels))
        del L,Rf; gc.collect()
    with (a.out/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary={"metadata":meta,"elapsed_seconds":time.time()-started,"results":full}
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({"model":a.model_id,"elapsed":summary["elapsed_seconds"],"rows":len(rows)},indent=2))

if __name__ == "__main__": main()
