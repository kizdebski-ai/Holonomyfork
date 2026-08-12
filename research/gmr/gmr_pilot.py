#!/usr/bin/env python3
"""GMR-v0.2 pilot: typed adjacent-layer OV path geometry.

This program reads only checkpoint tensors. It never tokenizes text, performs
inference, or uses gradients. For each selected pair of adjacent Transformer
layers it builds all residual/head OV paths P[j,i] = B_right[j] B_left[i],
where B_h = W_O,h W_V,h and index 0 denotes the residual identity.

A sketched path Gram matrix M is compared with an orbit-null R obtained by
independently conjugating each effective head with random orthogonal
Householder products. The generalized spectrum of (M, R) measures excess
cross-head/cross-layer organization beyond each head's local operator shape.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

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
            raise ValueError("query-head count is not divisible by KV-head count")
        return self.num_attention_heads // self.num_key_value_heads


@dataclass
class Factors:
    # O[h]: [d,r], V[h]: [r,d], effective B_h = O[h] @ V[h]
    O: torch.Tensor
    V: torch.Tensor


class SafeTensorStore:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.weight_map: dict[str, str] = {}
        indexes = sorted(model_dir.glob("*.safetensors.index.json"))
        if indexes:
            with indexes[0].open("r", encoding="utf-8") as f:
                self.weight_map = dict(json.load(f)["weight_map"])
        else:
            files = sorted(model_dir.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"No safetensors in {model_dir}")
            for file in files:
                with safe_open(file, framework="pt", device="cpu") as handle:
                    for key in handle.keys():
                        self.weight_map[key] = file.name

    def keys(self) -> Iterable[str]:
        return self.weight_map.keys()

    def get(self, name: str) -> torch.Tensor:
        file_name = self.weight_map[name]
        with safe_open(self.model_dir / file_name, framework="pt", device="cpu") as h:
            return h.get_tensor(name).float().contiguous()


def load_architecture(model_dir: Path) -> Architecture:
    with (model_dir / "config.json").open("r", encoding="utf-8") as f:
        c = json.load(f)
    d = int(c["hidden_size"])
    hq = int(c["num_attention_heads"])
    hkv = int(c.get("num_key_value_heads", hq))
    r = int(c.get("head_dim", d // hq))
    return Architecture(
        model_type=str(c.get("model_type", "unknown")),
        hidden_size=d,
        num_hidden_layers=int(c["num_hidden_layers"]),
        num_attention_heads=hq,
        num_key_value_heads=hkv,
        head_dim=r,
    )


def resolve_names(store: SafeTensorStore, layer: int) -> tuple[str, str]:
    candidates = [
        (f"model.layers.{layer}.self_attn.v_proj.weight",
         f"model.layers.{layer}.self_attn.o_proj.weight"),
        (f"transformer.h.{layer}.attn.v_proj.weight",
         f"transformer.h.{layer}.attn.o_proj.weight"),
    ]
    keys = set(store.keys())
    for v, o in candidates:
        if v in keys and o in keys:
            return v, o
    vm = sorted(k for k in keys if f".{layer}." in k and k.endswith("v_proj.weight"))
    om = sorted(k for k in keys if f".{layer}." in k and k.endswith("o_proj.weight"))
    if len(vm) == len(om) == 1:
        return vm[0], om[0]
    raise KeyError(f"Cannot resolve layer {layer}: V={vm[:5]}, O={om[:5]}")


def load_factors(store: SafeTensorStore, a: Architecture, layer: int) -> Factors:
    vn, on = resolve_names(store, layer)
    vw, ow = store.get(vn), store.get(on)
    d, hq, hkv, r, group = (
        a.hidden_size, a.num_attention_heads, a.num_key_value_heads,
        a.head_dim, a.q_per_kv,
    )
    if tuple(vw.shape) != (hkv * r, d):
        raise ValueError(f"Unexpected {vn} shape {tuple(vw.shape)}")
    if tuple(ow.shape) != (d, hq * r):
        raise ValueError(f"Unexpected {on} shape {tuple(ow.shape)}")
    V = torch.empty((hq, r, d), dtype=torch.float32)
    O = torch.empty((hq, d, r), dtype=torch.float32)
    for qh in range(hq):
        kvh = qh // group
        V[qh].copy_(vw[kvh*r:(kvh+1)*r, :])
        O[qh].copy_(ow[:, qh*r:(qh+1)*r])
    del vw, ow
    return Factors(O=O, V=V)


def random_probe(d: int, s: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((d, s), generator=g) / math.sqrt(s)


def labels(h: int) -> list[str]:
    out = []
    for j in range(h + 1):
        for i in range(h + 1):
            if i == j == 0: out.append("I")
            elif j == 0: out.append(f"L{i}")
            elif i == 0: out.append(f"R{j}")
            else: out.append(f"R{j}oL{i}")
    return out


def path_features(left: Factors, right: Factors, T: torch.Tensor) -> torch.Tensor:
    h, d, r = left.O.shape
    s = T.shape[1]
    # All left residual/head outputs.
    vt = torch.einsum("hrd,ds->hrs", left.V, T)
    xh = torch.einsum("hdr,hrs->hds", left.O, vt)
    X = torch.empty((h + 1, d, s), dtype=torch.float32)
    X[0].copy_(T); X[1:].copy_(xh)
    # Apply all right residual/head branches to every left branch.
    vx = torch.einsum("hrd,ids->hirs", right.V, X)
    yh = torch.einsum("hdr,hirs->hids", right.O, vx)
    Y = torch.empty((h + 1, h + 1, d, s), dtype=torch.float32)
    Y[0].copy_(X); Y[1:].copy_(yh)
    return Y.reshape((h + 1) ** 2, d * s).contiguous()


def moment(F: torch.Tensor, d: int) -> np.ndarray:
    M = torch.mm(F, F.T) / float(d)
    M = 0.5 * (M + M.T)
    return M.double().numpy()


def conjugate(f: Factors, gen: torch.Generator, reflections: int) -> Factors:
    O, V = f.O.clone(), f.V.clone()
    h, d, _ = O.shape
    for head in range(h):
        us = torch.randn((reflections, d), generator=gen)
        us /= torch.linalg.vector_norm(us, dim=1, keepdim=True).clamp_min(1e-12)
        for u in us:
            # O <- H O; V <- V H. Ordered reflections yield Q O and V Q^T.
            O[head] -= 2.0 * torch.outer(u, torch.mv(O[head].T, u))
            V[head] -= 2.0 * torch.outer(torch.mv(V[head], u), u)
    return Factors(O=O, V=V)


def reference(left: Factors, right: Factors, T: torch.Tensor, d: int,
              samples: int, reflections: int, seed: int) -> np.ndarray:
    mats = []
    for k in range(samples):
        gen = torch.Generator(device="cpu").manual_seed(seed + 104729*(k+1))
        nl = conjugate(left, gen, reflections)
        nr = conjugate(right, gen, reflections)
        mats.append(moment(path_features(nl, nr, T), d))
        del nl, nr
        gc.collect()
    R = np.mean(np.stack(mats), axis=0)
    return 0.5 * (R + R.T)


def generalized(M: np.ndarray, R: np.ndarray, tol: float = 1e-8,
                ridge: float = 1e-9) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    n = len(M)
    diag = np.diag(R)
    pos = diag[diag > 0]
    floor = (float(np.median(pos))*1e-12) if len(pos) else 1e-12
    D = np.diag(1.0 / np.sqrt(np.maximum(diag, floor)))
    Mp, Rp = D@M@D, D@R@D
    Mp, Rp = 0.5*(Mp+Mp.T), 0.5*(Rp+Rp.T)
    rr = ridge * max(float(np.trace(Rp))/n, 1.0)
    ev, U = np.linalg.eigh(Rp + rr*np.eye(n))
    keep = ev > tol * max(float(ev[-1]), 1e-30)
    W = U[:, keep] / np.sqrt(ev[keep])[None, :]
    C = W.T@Mp@W; C = 0.5*(C+C.T)
    lam, Z = np.linalg.eigh(C)
    lam = np.maximum(lam, 0.0)
    vec = D @ (W @ Z)
    vec /= np.linalg.norm(vec, axis=0, keepdims=True).clip(min=1e-30)
    kept = ev[keep]
    return lam, vec, {
        "reference_rank": float(keep.sum()),
        "reference_condition": float(kept.max()/kept.min()),
        "ridge": float(rr),
    }


def metrics(lam: np.ndarray) -> dict[str, float]:
    x = np.clip(lam, 1e-12, None); z = np.log(x)
    out = {
        "lambda_min": float(x.min()), "lambda_max": float(x.max()),
        "lambda_mean": float(x.mean()), "lambda_median": float(np.median(x)),
        "log_lambda_mean": float(z.mean()), "log_lambda_std": float(z.std()),
        "relational_deviation_rms": float(np.sqrt(np.mean(z*z))),
        "fraction_below_0_10": float(np.mean(x < .10)),
        "fraction_below_0_25": float(np.mean(x < .25)),
        "fraction_below_0_50": float(np.mean(x < .50)),
        "fraction_above_2": float(np.mean(x > 2.0)),
        "fraction_above_4": float(np.mean(x > 4.0)),
    }
    for q in (.01,.05,.10,.25,.50,.75,.90,.95,.99):
        out[f"lambda_q{int(q*100):02d}"] = float(np.quantile(x,q))
    return out


def relation_summary(lam: np.ndarray, vec: np.ndarray, names: Sequence[str],
                     count: int = 5, terms: int = 16) -> list[dict[str, Any]]:
    out=[]
    for k in range(min(count,len(lam))):
        order=np.argsort(np.abs(vec[:,k]))[::-1][:terms]
        out.append({"lambda":float(lam[k]),"terms":[
            {"path":names[int(i)],"coefficient":float(vec[int(i),k])} for i in order
        ]})
    return out


def windows(n_layers: int, count: int) -> list[int]:
    return sorted(set(int(round(x)) for x in np.linspace(0,n_layers-2,min(count,n_layers-1))))


def self_test() -> None:
    torch.manual_seed(7); d,h,r,s=24,3,4,2
    L=Factors(torch.randn(h,d,r),torch.randn(h,r,d))
    R=Factors(torch.randn(h,d,r),torch.randn(h,r,d))
    T=random_probe(d,s,11)
    F=path_features(L,R,T)
    BsL=[torch.eye(d)]+[L.O[i]@L.V[i] for i in range(h)]
    BsR=[torch.eye(d)]+[R.O[i]@R.V[i] for i in range(h)]
    direct=torch.stack([(BsR[j]@BsL[i]@T).reshape(-1)
                        for j in range(h+1) for i in range(h+1)])
    assert torch.allclose(F,direct,atol=2e-4,rtol=2e-4)
    assert np.linalg.eigvalsh(moment(F,d)).min() > -1e-4
    gen=torch.Generator().manual_seed(13)
    C=conjugate(L,gen,4)
    assert torch.allclose(torch.linalg.svdvals(L.O[0]@L.V[0]),
                          torch.linalg.svdvals(C.O[0]@C.V[0]),
                          atol=5e-3,rtol=5e-3)
    print("self-test passed")


def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument("--model-id",default="Qwen/Qwen3-0.6B")
    p.add_argument("--revision",default="main")
    p.add_argument("--output",type=Path,default=Path("gmr-output"))
    p.add_argument("--cache",type=Path,default=Path(".gmr-cache"))
    p.add_argument("--num-windows",type=int,default=5)
    p.add_argument("--probe-dim",type=int,default=2)
    p.add_argument("--probe-seeds",type=int,default=2)
    p.add_argument("--null-samples",type=int,default=4)
    p.add_argument("--reflections",type=int,default=4)
    p.add_argument("--seed",type=int,default=20260812)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    torch.set_grad_enabled(False); torch.set_num_threads(min(4,os.cpu_count() or 1))
    np.random.seed(args.seed); random.seed(args.seed)
    if args.self_test: self_test(); return 0
    args.output.mkdir(parents=True,exist_ok=True); args.cache.mkdir(parents=True,exist_ok=True)
    start=time.time()
    model_dir=Path(snapshot_download(repo_id=args.model_id,revision=args.revision,
        cache_dir=args.cache,allow_patterns=["config.json","model*.safetensors","*.safetensors.index.json"]))
    a=load_architecture(model_dir); store=SafeTensorStore(model_dir)
    wins=windows(a.num_hidden_layers,args.num_windows); names=labels(a.num_attention_heads)
    records=[]; details=[]
    for li,l in enumerate(wins):
        print(f"window {li+1}/{len(wins)}: {l}->{l+1}",flush=True)
        left,right=load_factors(store,a,l),load_factors(store,a,l+1)
        for ps in range(args.probe_seeds):
            t0=time.time(); seed=args.seed+1000003*ps+10007*l
            T=random_probe(a.hidden_size,args.probe_dim,seed)
            M=moment(path_features(left,right,T),a.hidden_size)
            R=reference(left,right,T,a.hidden_size,args.null_samples,args.reflections,seed+99991)
            lam,vec,diag=generalized(M,R); met=metrics(lam)
            met.update({"real_trace":float(np.trace(M)),"reference_trace":float(np.trace(R)),
                        "trace_ratio":float(np.trace(M)/max(np.trace(R),1e-30))})
            row={"model_id":args.model_id,"left_layer":l,"right_layer":l+1,
                 "probe_seed":seed,"path_count":len(names),"elapsed_seconds":time.time()-t0,
                 **diag,**met}
            records.append(row)
            details.append({**row,"generalized_eigenvalues":[float(x) for x in lam],
                            "smallest_relations":relation_summary(lam,vec,names)})
            print(f"  probe {ps+1}: q05={met['lambda_q05']:.4g}, median={met['lambda_median']:.4g}, q95={met['lambda_q95']:.4g}",flush=True)
            del T,M,R,lam,vec; gc.collect()
        del left,right; gc.collect()
    with (args.output/"details.json").open("w") as f: json.dump(details,f,indent=2)
    with (args.output/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    keys=[k for k in records[0] if isinstance(records[0][k],(int,float)) and k not in {"left_layer","right_layer","probe_seed"}]
    summary={"system":"GMR-v0.2 typed adjacent-layer OV path geometry",
             "model_id":args.model_id,"revision":args.revision,"architecture":asdict(a),
             "windows":wins,"configuration":vars(args)|{"output":str(args.output),"cache":str(args.cache)},
             "aggregate":{k:{"mean":float(np.mean([r[k] for r in records])),
                              "std":float(np.std([r[k] for r in records])),
                              "min":float(np.min([r[k] for r in records])),
                              "max":float(np.max([r[k] for r in records]))} for k in keys},
             "runtime_seconds":time.time()-start,"torch":torch.__version__,"python":sys.version,
             "platform":platform.platform(),
             "null_note":"Finite random Householder products approximate the orthogonal orbit null; they are not exact Haar draws."}
    with (args.output/"summary.json").open("w") as f: json.dump(summary,f,indent=2,default=str)
    print(json.dumps(summary,indent=2,default=str),flush=True)
    return 0

if __name__=="__main__": raise SystemExit(main())
