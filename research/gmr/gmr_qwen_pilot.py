#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, gc, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


def config(path: Path):
    c=json.loads((path/'config.json').read_text())
    d=int(c['hidden_size']); h=int(c['num_attention_heads']); kv=int(c.get('num_key_value_heads',h))
    return c,d,h,kv,int(c.get('head_dim',d//h)),int(c['num_hidden_layers'])


class Store:
    def __init__(self,path:Path):
        self.path=path; self.map={}
        idx=list(path.glob('*.safetensors.index.json'))
        if idx: self.map=json.loads(idx[0].read_text())['weight_map']
        else:
            for f in path.glob('*.safetensors'):
                with safe_open(f,framework='pt',device='cpu') as s:
                    for k in s.keys(): self.map[k]=f.name
    def get(self,k):
        with safe_open(self.path/self.map[k],framework='pt',device='cpu') as s: return s.get_tensor(k).float()


def factors(store,layer,d,h,kv,r):
    v=store.get(f'model.layers.{layer}.self_attn.v_proj.weight')
    o=store.get(f'model.layers.{layer}.self_attn.o_proj.weight')
    assert tuple(v.shape)==(kv*r,d) and tuple(o.shape)==(d,h*r)
    g=h//kv; V=torch.empty(h,r,d); O=torch.empty(h,d,r)
    for q in range(h):
        k=q//g; V[q]=v[k*r:(k+1)*r]; O[q]=o[:,q*r:(q+1)*r]
    return O,V


def probe(d,s,seed):
    g=torch.Generator().manual_seed(seed)
    return torch.randn(d,s,generator=g)/math.sqrt(s)


def paths(left,right,T):
    O1,V1=left; O2,V2=right; h,d,r=O1.shape; s=T.shape[1]
    X=torch.empty(h+1,d,s); X[0]=T
    X[1:]=torch.einsum('hdr,hrs->hds',O1,torch.einsum('hrd,ds->hrs',V1,T))
    Y=torch.empty(h+1,h+1,d,s); Y[0]=X
    Y[1:]=torch.einsum('hdr,hirs->hids',O2,torch.einsum('hrd,ids->hirs',V2,X))
    return Y.reshape((h+1)**2,d*s)


def gram(F,d):
    M=F@F.T/float(d); return ((M+M.T)*.5).double().numpy()


def fwht(x,dim):
    x=x.movedim(dim,-1).contiguous(); sh=x.shape; n=sh[-1]; assert n&(n-1)==0
    y=x.reshape(-1,n).clone(); k=1
    while k<n:
        z=y.view(-1,n//(2*k),2*k); a=z[...,:k].clone(); b=z[...,k:2*k].clone()
        z[...,:k]=a+b; z[...,k:2*k]=a-b; k*=2
    return (y/math.sqrt(n)).reshape(sh).movedim(-1,dim).contiguous()


def mix(f,g,rounds=2):
    O,V=f; O=O.clone(); V=V.clone(); h,d,_=O.shape; assert d&(d-1)==0
    for _ in range(rounds):
        ss=[]
        for _ in range(3): ss.append((2*torch.randint(0,2,(1,d),generator=g)-1).float().expand(h,-1))
        for s in ss[:2]: O=fwht(O*s[:,:,None],1)
        O=O*ss[2][:,:,None]
        for s in ss[:2]: V=fwht(V*s[:,None,:],2)
        V=V*ss[2][:,None,:]
    return O,V


def reference(left,right,T,d,n,rounds,seed):
    out=[]
    for i in range(n):
        g=torch.Generator().manual_seed(seed+104729*(i+1))
        out.append(gram(paths(mix(left,g,rounds),mix(right,g,rounds),T),d))
        gc.collect()
    R=np.mean(out,axis=0); return (R+R.T)*.5


def spectrum(M,R):
    n=len(M); diag=np.diag(R); floor=max(np.median(diag[diag>0])*1e-12,1e-15)
    D=np.diag(1/np.sqrt(np.maximum(diag,floor))); A=D@M@D; B=D@R@D
    A=(A+A.T)*.5; B=(B+B.T)*.5; ridge=1e-8*max(np.trace(B)/n,1)
    e,U=np.linalg.eigh(B+ridge*np.eye(n)); keep=e>1e-8*e[-1]
    W=U[:,keep]/np.sqrt(e[keep])[None,:]; C=W.T@A@W; C=(C+C.T)*.5
    x=np.maximum(np.linalg.eigvalsh(C),1e-12)
    return x,int(keep.sum()),float(e[keep].max()/e[keep].min())


def summarize(x):
    lx=np.log(x); q=lambda p:float(np.quantile(x,p))
    return {'lambda_min':float(x.min()),'lambda_mean':float(x.mean()),'lambda_median':q(.5),'lambda_max':float(x.max()),
            'lambda_q05':q(.05),'lambda_q10':q(.1),'lambda_q25':q(.25),'lambda_q75':q(.75),'lambda_q90':q(.9),'lambda_q95':q(.95),
            'log_lambda_mean':float(lx.mean()),'log_lambda_std':float(lx.std()),'relational_deviation_rms':float(np.sqrt(np.mean(lx*lx))),
            'fraction_below_0_5':float(np.mean(x<.5)),'fraction_above_2':float(np.mean(x>2))}


def selftest():
    torch.manual_seed(1); d,h,r,s=32,3,5,2
    L=(torch.randn(h,d,r),torch.randn(h,r,d)); R=(torch.randn(h,d,r),torch.randn(h,r,d)); T=probe(d,s,7)
    F=paths(L,R,T); assert F.shape==((h+1)**2,d*s); assert np.linalg.eigvalsh(gram(F,d)).min()>-1e-4
    g=torch.Generator().manual_seed(9); L2=mix(L,g)
    for i in range(h): assert torch.allclose(torch.linalg.svdvals(L[0][i]@L[1][i]),torch.linalg.svdvals(L2[0][i]@L2[1][i]),atol=2e-3,rtol=2e-3)
    print('self-test passed')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--model-id',default='Qwen/Qwen3-0.6B'); p.add_argument('--out',type=Path,default=Path('gmr-output'))
    p.add_argument('--cache',type=Path,default=Path('.cache-hf')); p.add_argument('--windows',default=''); p.add_argument('--probe-dim',type=int,default=2)
    p.add_argument('--probe-seeds',type=int,default=2); p.add_argument('--null-samples',type=int,default=4); p.add_argument('--mixing-rounds',type=int,default=2)
    p.add_argument('--seed',type=int,default=20260812); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    torch.set_grad_enabled(False); torch.set_num_threads(min(os.cpu_count() or 1,4))
    if a.self_test: selftest(); return
    a.out.mkdir(parents=True,exist_ok=True); a.cache.mkdir(parents=True,exist_ok=True)
    path=Path(snapshot_download(a.model_id,cache_dir=a.cache,allow_patterns=['config.json','model*.safetensors','*.safetensors.index.json']))
    c,d,h,kv,r,nlayers=config(path); store=Store(path)
    windows=[int(x) for x in a.windows.split(',') if x] or sorted(set(round(x) for x in np.linspace(0,nlayers-2,3)))
    meta={'model_id':a.model_id,'model_type':c.get('model_type'),'hidden_size':d,'heads':h,'kv_heads':kv,'head_dim':r,'layers':nlayers,
          'windows':windows,'probe_dim':a.probe_dim,'probe_seeds':a.probe_seeds,'null_samples':a.null_samples,'null':'layer-shared structured orthogonal'}
    (a.out/'metadata.json').write_text(json.dumps(meta,indent=2)); rows=[]; start=time.time()
    for l in windows:
        print(f'window {l}->{l+1}',flush=True); L=factors(store,l,d,h,kv,r); Rr=factors(store,l+1,d,h,kv,r)
        for pi in range(a.probe_seeds):
            t=time.time(); seed=a.seed+1000003*pi+10007*l; T=probe(d,a.probe_dim,seed)
            M=gram(paths(L,Rr,T),d); N=reference(L,Rr,T,d,a.null_samples,a.mixing_rounds,seed+99991)
            x,rank,cond=spectrum(M,N); row={'model_id':a.model_id,'left_layer':l,'probe':pi,'reference_rank':rank,'reference_condition':cond,
                'trace_ratio':float(np.trace(M)/np.trace(N)),'seconds':time.time()-t,**summarize(x)}; rows.append(row)
            print(f" q05={row['lambda_q05']:.4g} med={row['lambda_median']:.4g} q95={row['lambda_q95']:.4g} {row['seconds']:.1f}s",flush=True)
            np.savez_compressed(a.out/f'layers_{l:02d}_{l+1:02d}_probe_{pi}.npz',M=M,R=N,eigenvalues=x); gc.collect()
        del L,Rr; gc.collect()
    with (a.out/'metrics.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary={'metadata':meta,'elapsed_seconds':time.time()-start,'rows':rows}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
