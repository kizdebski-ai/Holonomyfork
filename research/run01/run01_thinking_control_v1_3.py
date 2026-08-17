#!/usr/bin/env python3
"""RUN01 Stage-2 thinking-control instrument v1.3.

Matched, capability-free controls for latent execution geometry:
- neutral prompt with thinking-capable chat mode kept ON;
- explicit think;
- explicit verify/self-check;
- explicit revise/correct-a-prior-attempt;
- neutral prompt with native thinking mode requested OFF when supported.

Stores shared multi-seed projected hidden-state trajectories at final and selected depths.
No answer scoring, no benchmark/capability inference.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, time
from pathlib import Path
from typing import Any
import numpy as np
import torch

CONDITIONS = [
    ("neutral_on", "Solve 37 + 58 and give the answer.", True),
    ("think", "Solve 37 + 58. Think step by step, then give the answer.", True),
    ("verify", "Solve 37 + 58. Think, verify your work, then give the answer.", True),
    ("revise", "A prior attempt says 37 + 58 = 94. Re-evaluate it, correct anything wrong, verify, then answer.", True),
    ("neutral_off", "Solve 37 + 58 and give the answer.", False),
]

def stable_seed(*parts: object) -> int:
    payload="|".join(map(str,parts)).encode()
    return int.from_bytes(hashlib.blake2b(payload,digest_size=8).digest(),"little") & 0x7fffffff

def format_prompt(tokenizer,text:str,thinking:bool):
    if not getattr(tokenizer,"chat_template",None):
        return text,"raw_no_chat_template"
    variants=[
        [{"role":"user","content":text}],
        [{"role":"user","content":[{"type":"text","text":text}]}],
    ]
    attempts=[
        (f"native_chat_thinking_{str(thinking).lower()}",{"enable_thinking":thinking}),
        ("native_chat_default",{}),
    ]
    errors=[]
    for messages in variants:
        for label,extra in attempts:
            try:
                rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**extra)
                if isinstance(rendered,str) and rendered:
                    return rendered,label
            except Exception as exc:
                errors.append(f"{label}:{type(exc).__name__}")
    return text,"raw_chat_template_failed:"+",".join(errors[:4])

def random_projection(input_dim:int,output_dim:int,seed:int)->torch.Tensor:
    gen=torch.Generator(device="cpu").manual_seed(seed)
    p=torch.randn(input_dim,output_dim,generator=gen,dtype=torch.float32)/math.sqrt(output_dim)
    return p

def projection_bank(model_id:str,hidden_dim:int,output_dim:int,seeds:int):
    return [random_projection(hidden_dim,output_dim,stable_seed(model_id,"thinking-control-v1.3",i,hidden_dim)) for i in range(seeds)]

def find_hidden(output:Any):
    direct=getattr(output,"hidden_states",None)
    if direct is not None:return tuple(direct)
    for name in ("language_model_output","text_model_output","model_output","decoder_output"):
        nested=getattr(output,name,None)
        if nested is not None and getattr(nested,"hidden_states",None) is not None:return tuple(nested.hidden_states)
    if isinstance(output,dict):
        for value in output.values():
            if hasattr(value,"hidden_states") and value.hidden_states is not None:return tuple(value.hidden_states)
    return None

def find_logits(output:Any):
    direct=getattr(output,"logits",None)
    if direct is not None:return direct
    for name in ("language_model_output","text_model_output","model_output"):
        nested=getattr(output,name,None)
        if nested is not None and getattr(nested,"logits",None) is not None:return nested.logits
    return None

def observables(logits:torch.Tensor):
    v=logits[0,-1].float();lp=torch.log_softmax(v,dim=-1);p=lp.exp();entropy=float(-(p*lp).sum())
    top=torch.topk(v,k=min(2,v.numel())).values
    return {"entropy":entropy,"normalized_entropy":entropy/max(math.log(v.numel()),1e-12),"top_logit_gap":float(top[0]-top[1]) if len(top)>1 else 0.0,"argmax":int(torch.argmax(v))}

def load(model_id:str,revision:str|None,cache_dir:str):
    from transformers import AutoConfig,AutoModel,AutoModelForCausalLM,AutoTokenizer
    config=AutoConfig.from_pretrained(model_id,revision=revision,trust_remote_code=True,cache_dir=cache_dir)
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision,trust_remote_code=True,cache_dir=cache_dir)
    candidates=[("AutoModelForCausalLM",AutoModelForCausalLM)]
    try:
        from transformers import AutoModelForImageTextToText
        candidates.append(("AutoModelForImageTextToText",AutoModelForImageTextToText))
    except Exception:pass
    candidates.append(("AutoModel",AutoModel));errors=[]
    for label,cls in candidates:
        try:
            model=cls.from_pretrained(model_id,revision=revision,trust_remote_code=True,cache_dir=cache_dir,dtype=torch.float32,low_cpu_mem_usage=True,attn_implementation="eager")
            model.eval();return config,tok,model,label,errors
        except Exception as exc:errors.append(f"{label}:{type(exc).__name__}:{exc}")
    raise RuntimeError("\n".join(errors))

def run_condition(model,tok,text:str,thinking:bool,steps:int,projections):
    rendered,mode=format_prompt(tok,text,thinking);enc=tok(rendered,return_tensors="pt",add_special_tokens=False)
    input_ids=enc["input_ids"];attention_mask=enc.get("attention_mask",torch.ones_like(input_ids))
    trajectory=[[] for _ in projections];depth_trajectory=[[] for _ in projections];depth_indices=None;rows=[];generated=[]
    with torch.inference_mode():
        for step in range(steps):
            out=model(input_ids=input_ids,attention_mask=attention_mask,output_hidden_states=True,use_cache=False,return_dict=True)
            hidden=find_hidden(out);logits=find_logits(out)
            if hidden is None or logits is None:raise RuntimeError("hidden/logits unavailable")
            if depth_indices is None:depth_indices=sorted(set(round(f*(len(hidden)-1)) for f in (0.0,.25,.5,.75,1.0)))
            final=hidden[-1][0,-1].detach().cpu().float();selected=[hidden[d][0,-1].detach().cpu().float() for d in depth_indices]
            for s,p in enumerate(projections):
                trajectory[s].append((final@p).numpy());depth_trajectory[s].append(np.asarray([(x@p).numpy() for x in selected],dtype=np.float32))
            obs=observables(logits);nid=obs["argmax"];generated.append(nid);rows.append({"step":step,"token_id":nid,**obs})
            nt=torch.tensor([[nid]],dtype=input_ids.dtype);input_ids=torch.cat([input_ids,nt],dim=1);attention_mask=torch.cat([attention_mask,torch.ones_like(nt)],dim=1)
    return {"trajectory":np.asarray(trajectory,dtype=np.float32),"depth_trajectory":np.asarray(depth_trajectory,dtype=np.float32),"depth_indices":np.asarray(depth_indices,dtype=np.int32),"records":rows,"prompt_mode":mode,"rendered_sha256":hashlib.sha256(rendered.encode()).hexdigest(),"input_tokens":int(enc["input_ids"].shape[-1]),"generated_ids":generated,"generated_text":tok.decode(generated,skip_special_tokens=False)}

def self_test():
    assert len(CONDITIONS)==5 and CONDITIONS[0][1]==CONDITIONS[-1][1]
    assert CONDITIONS[0][2] is True and CONDITIONS[-1][2] is False
    print(json.dumps({"self_test":"ok","conditions":[x[0] for x in CONDITIONS]}))

def main(args):
    torch.set_num_threads(args.threads);started=time.time();out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    config,tok,model,loader,load_errors=load(args.model_id,args.revision,args.cache_dir)
    rendered,_=format_prompt(tok,CONDITIONS[0][1],CONDITIONS[0][2]);enc=tok(rendered,return_tensors="pt",add_special_tokens=False)
    with torch.inference_mode():probe=model(**{k:v for k,v in enc.items() if isinstance(v,torch.Tensor)},output_hidden_states=True,use_cache=False,return_dict=True)
    hidden=find_hidden(probe)
    if hidden is None:raise RuntimeError("probe hidden states unavailable")
    projections=projection_bank(args.model_id,int(hidden[-1].shape[-1]),args.projection_dim,args.projection_seeds)
    trajectories=[];depth_trajectories=[];condition_meta=[];token_rows=[];depth_indices=None
    for name,text,thinking in CONDITIONS:
        result=run_condition(model,tok,text,thinking,args.steps,projections);trajectories.append(result["trajectory"]);depth_trajectories.append(result["depth_trajectory"])
        if depth_indices is None:depth_indices=result["depth_indices"]
        condition_meta.append({"condition":name,"prompt":text,"thinking_requested":thinking,"prompt_mode":result["prompt_mode"],"rendered_sha256":result["rendered_sha256"],"input_tokens":result["input_tokens"],"generated_ids":result["generated_ids"],"generated_text":result["generated_text"]})
        for row in result["records"]:token_rows.append({"condition":name,**row})
    np.savez_compressed(out/"thinking_control_v1_3.npz",trajectory=np.asarray(trajectories,dtype=np.float32),depth_trajectory=np.asarray(depth_trajectories,dtype=np.float32),depth_indices=np.asarray(depth_indices,dtype=np.int32),condition_names=np.asarray([x[0] for x in CONDITIONS]),thinking_requested=np.asarray([x[2] for x in CONDITIONS],dtype=np.int8))
    with (out/"tokens_v1_3.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(token_rows[0]));w.writeheader();w.writerows(token_rows)
    summary={"schema":"run01-thinking-control-v1.3","model_id":args.model_id,"revision":args.revision,"loader":loader,"loader_errors_before_success":load_errors,"config_class":type(config).__name__,"model_class":type(model).__name__,"parameter_count":int(sum(p.numel() for p in model.parameters())),"projection_dim":args.projection_dim,"projection_seeds":args.projection_seeds,"steps":args.steps,"conditions":condition_meta,"depth_indices":[int(x) for x in depth_indices],"elapsed_seconds":time.time()-started,"capability_measured":False,"ha_computed_online":False,"analysis_contract":["Compare neutral_on vs think/verify/revise to isolate instruction-sensitive geometry.","Compare neutral_on vs neutral_off separately to isolate native thinking-mode effects where supported.","Primary targets are increment reversal, recurrence, path signatures, and reasoning-step x depth HA.","Do not score answer correctness or infer capability."],"loss_ledger":{"trajectory":"finite greedy trajectory only","projection":"24D shared random projections, three seeds","conditions":"single arithmetic content held fixed except revise condition includes a wrong prior answer","native_thinking":"support depends on tokenizer/chat-template implementation","capability":"not measured"}}
    (out/"summary_v1_3.json").write_text(json.dumps(summary,indent=2));print(json.dumps({"model":args.model_id,"conditions":[x["condition"] for x in condition_meta],"modes":[x["prompt_mode"] for x in condition_meta],"elapsed":summary["elapsed_seconds"]},indent=2))

def parse():
    p=argparse.ArgumentParser();p.add_argument("--model-id");p.add_argument("--revision");p.add_argument("--output-dir");p.add_argument("--cache-dir");p.add_argument("--projection-dim",type=int,default=24);p.add_argument("--projection-seeds",type=int,default=3);p.add_argument("--steps",type=int,default=16);p.add_argument("--threads",type=int,default=4);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if not a.self_test and (not a.model_id or not a.output_dir or not a.cache_dir):p.error("model/output/cache required")
    return a

if __name__=="__main__":
    args=parse();self_test() if args.self_test else main(args)
