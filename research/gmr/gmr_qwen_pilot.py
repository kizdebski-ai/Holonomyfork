#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, gc, json, math, os, platform, random, sys, time
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

class Store:
    def __init__(self,p):
        self.p=Path(p); self.m={}
        idx=list(self.p.glob('*.safetensors.index.json'))
        if idx: self.m=json.loads(idx[0].read_text())['weight_map']
        else:
            for f in self.p.glob('*.safetensors'):
                with safe_open(f,framework='pt',device='cpu') as h:
                    for k in h.keys(): self.m[k]=f.name
    def get(self,k):
        with safe_open(self.p/self.m[k],framework='pt',device='cpu') as h:
            return h.get_tensor(k).float().contiguous()

def arch(p):
    c=json.loads((Path(p)/'config.json').read_text())
    d=int(c['hidden_size']); h=int(c['num_attention_heads']); kv=int(c.get('num_key_value_heads',h))
    return dict(model_type=c.get('model_type',''),d=d,h=h,kv=kv,r=int(c.get('head_dim',d//h)),L=int(c['num_hidden_layers']))

def factors(S,A,l):
    v=S.get(f'model.layers.{l}.self_attn.v_proj.weight'); o=S.get(f'model.layers.{l}.self_attn.o_proj.weight')
    d,h,kv,r=A['d'],A['h'],A['kv'],A['r']
    if tuple(v.shape)==(d,kv*r): v=v.T.contiguous()
    if tuple(o.shape)==(h*r,d): o=o.T.contiguous()
    assert tuple(v.shape)==(kv*r,d),(v.shape,(kv*r,d)); assert tuple(o.shape)==(d,h*r),(o.shape,(d,h*r))
    return o.reshape(d,h,r).permute(1,0,2).contiguous(),v.reshape(kv,r,d).contiguous(),torch.arange(h)//(h//kv)

def probe(d,s,seed):
    g=torch.Generator().manual_seed(seed); return torch.randn(d,s,generator=g)/math.sqrt(s)

def heads(F,x):
    O,V,q=F; QV=V[q]
    if x.ndim==2: return torch.einsum('hdr,hrs->hds',O,torch.einsum('hrd,ds->hrs',QV,x))
    return torch.einsum('hdr,hnrs->hnds',O,torch.einsum('hrd,nds->hnrs',QV,x))

def paths(L,R,T):
    hl,d,_=L[0].shape; hr=R[0].shape[0]; s=T.shape[1]
    x=torch.empty(hl+1,d,s); x[0]=T; x[1:]=heads(L,T)
    y=torch.empty(hr+1,hl+1,d,s); y[0]=x; y[1:]=heads(R,x)
    return y.reshape((hr+1)*(hl+1),d*s)

def gram(F,d):
    M=F@F.T/float(d); return (0.5*(M+M.T)).double().numpy()

def conj(F,g,n):
    O,V,q=F; O=O.clone(); V=V.clone(); kv,r,d=V.shape
    for z in range(kv):
        ids=torch.nonzero(q==z).flatten(); U=torch.randn(n,d,generator=g); U/=torch.linalg.vector_norm(U,dim=1,keepdim=True)
        for u in U:
            oh=O[ids]; c=torch.einsum('d,hdr->hr',u,oh); O[ids]=oh-2*torch.einsum('d,hr->hdr',u,c)
            c=V[z]@u; V[z]-=2*torch.outer(c,u)
    return O,V,q.clone()

def reference(L,R,T,d,n,reflections,seed):
    out=[]
    for k in range(n):
        g=torch.Generator().manual_seed(seed+104729*(k+1)); a=conj(L,g,reflections); b=conj(R,g,reflections)
        out.append(gram(paths(a,b,T),d)); del a,b; gc.collect()
    X=np.mean(np.stack(out),axis=0); return 0.5*(X+X.T)

def geig(M,R,tol=1e-8,ridge=1e-8):
    n=len(M); z=np.diag(R); pos=z[z>0]; floor=(np.median(pos)*1e-12 if len(pos) else 1e-12)
    s=1/np.sqrt(np.maximum(z,floor)); Mp=s[:,None]*M*s[None,:]; Rp=s[:,None]*R*s[None,:]
    Mp=0.5*(Mp+Mp.T); Rp=0.5*(Rp+Rp.T); ra=ridge*max(np.trace(Rp)/n,1); Rp+=ra*np.eye(n)
    e,U=np.linalg.eigh(Rp); keep=e>tol*max(e[-1],1e-30); W=U[:,keep]/np.sqrt(e[keep])[None,:]
    C=W.T@Mp@W; v,Q=np.linalg.eigh(0.5*(C+C.T)); v=np.maximum(v,0); X=s[:,None]*(W@Q); X/=np.linalg.norm(X,axis=0,keepdims=True).clip(min=1e-30)
    return v,X,dict(rank=int(keep.sum()),condition=float(e[keep].max()/e[keep].min()),ridge=float(ra))

def metrics(v):
    x=np.clip(v,1e-12,None); l=np.log(x); o=dict(n=len(x),lambda_min=float(x.min()),lambda_max=float(x.max()),lambda_mean=float(x.mean()),lambda_median=float(np.median(x)),log_lambda_mean=float(l.mean()),log_lambda_std=float(l.std()),relational_deviation_rms=float(np.sqrt(np.mean(l*l))))
    for q in (.01,.05,.1,.25,.5,.75,.9,.95,.99): o[f'lambda_q{int(q*100):02d}']=float(np.quantile(x,q))
    for t in (.1,.25,.5,.75): o[f'frac_below_{t:g}']=float(np.mean(x<t))
    for t in (1.5,2,4): o[f'frac_above_{t:g}']=float(np.mean(x>t))
    return o

def labels(h):
    return [('I' if i==j==0 else f'L{i}' if j==0 else f'R{j}' if i==0 else f'R{j}oL{i}') for j in range(h+1) for i in range(h+1)]

def relation(v,X,names,k=5,terms=12):
    out=[]
    for a in range(min(k,len(v))):
        order=np.argsort(np.abs(X[:,a]))[::-1][:terms]; out.append(dict(index=a,lambda_=float(v[a]),terms=[dict(path=names[int(i)],coef=float(X[int(i),a])) for i in order]))
    return out

def pangle(A,B,q=8):
    q=min(q,A.shape[1],B.shape[1]); A=np.linalg.qr(A[:,:q])[0]; B=np.linalg.qr(B[:,:q])[0]; s=np.linalg.svd(A.T@B,compute_uv=False).clip(0,1); a=np.arccos(s)
    return dict(q=q,max_angle=float(a.max(initial=0)),mean_angle=float(a.mean()),chordal=float(np.sqrt(np.sum(1-s*s))))

def selftest():
    torch.manual_seed(3); d,h,kv,r=24,4,2,4; q=torch.arange(h)//2
    A=(torch.randn(h,d,r)/math.sqrt(d),torch.randn(kv,r,d)/math.sqrt(d),q); B=(torch.randn(h,d,r)/math.sqrt(d),torch.randn(kv,r,d)/math.sqrt(d),q); T=probe(d,3,8)
    F=paths(A,B,T); Bs1=[torch.eye(d)]+[A[0][i]@A[1][q[i]] for i in range(h)]; Bs2=[torch.eye(d)]+[B[0][i]@B[1][q[i]] for i in range(h)]
    D=torch.stack([(Bs2[j]@Bs1[i]@T).reshape(-1) for j in range(h+1) for i in range(h+1)]); assert torch.allclose(F,D,atol=2e-5,rtol=2e-5); assert np.linalg.eigvalsh(gram(F,d)).min()>-1e-5
    C=conj(A,torch.Generator().manual_seed(5),4)
    for i in range(h): assert torch.allclose(torch.linalg.svdvals(A[0][i]@A[1][q[i]]),torch.linalg.svdvals(C[0][i]@C[1][q[i]]),atol=3e-4,rtol=3e-4)
    print('self-test passed')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model-id',default='Qwen/Qwen3-0.6B'); p.add_argument('--output-dir',type=Path,default=Path('gmr-output')); p.add_argument('--cache-dir',type=Path,default=Path('.cache')); p.add_argument('--num-windows',type=int,default=3); p.add_argument('--probe-dim',type=int,default=4); p.add_argument('--probe-seeds',type=int,default=3); p.add_argument('--null-samples',type=int,default=4); p.add_argument('--reflections',type=int,default=8); p.add_argument('--seed',type=int,default=20260812); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    torch.set_grad_enabled(False); torch.set_num_threads(max(1,min(os.cpu_count() or 1,4)))
    if a.self_test: selftest(); return
    a.output_dir.mkdir(parents=True,exist_ok=True); start=time.time(); root=Path(snapshot_download(a.model_id,cache_dir=a.cache_dir,allow_patterns=['config.json','model*.safetensors','*.safetensors.index.json']))
    A=arch(root); S=Store(root); windows=sorted(set(int(round(x)) for x in np.linspace(0,A['L']-2,min(a.num_windows,A['L']-1)))); names=labels(A['h']); rows=[]; summaries=[]
    meta=dict(system='GMR-v0.2',model_id=a.model_id,architecture=A,windows=windows,probe_dim=a.probe_dim,probe_seeds=a.probe_seeds,null_samples=a.null_samples,reflections=a.reflections,notes=['right-probe estimator','finite Householder orbit null','GQA grouping preserved','not a capability score']); (a.output_dir/'metadata.json').write_text(json.dumps(meta,indent=2))
    for l in windows:
        print(f'window {l}->{l+1}',flush=True); L=factors(S,A,l); R=factors(S,A,l+1); vecs=[]; vals=[]
        for z in range(a.probe_seeds):
            t=time.time(); sd=a.seed+1000003*z+10007*l; T=probe(A['d'],a.probe_dim,sd); M=gram(paths(L,R,T),A['d']); N=reference(L,R,T,A['d'],a.null_samples,a.reflections,sd+99991); v,X,diag=geig(M,N); m=metrics(v); m.update(real_trace=float(np.trace(M)),null_trace=float(np.trace(N)),trace_ratio=float(np.trace(M)/max(np.trace(N),1e-30)))
            payload=dict(model_id=a.model_id,left_layer=l,right_layer=l+1,probe=z,probe_seed=sd,metrics=m,reference=diag,relations=relation(v,X,names),elapsed=time.time()-t); (a.output_dir/f'layers_{l:02d}_{l+1:02d}_probe_{z}.json').write_text(json.dumps(payload,indent=2)); np.savez_compressed(a.output_dir/f'layers_{l:02d}_{l+1:02d}_probe_{z}.npz',M=M,R=N,eigenvalues=v,eigenvectors=X[:,:16],labels=np.array(names)); row=dict(model_id=a.model_id,left_layer=l,right_layer=l+1,probe=z,elapsed=payload['elapsed'],**m,**{f'ref_{k}':w for k,w in diag.items()}); rows.append(row); vecs.append(X); vals.append(v); print(f" probe {z}: q05={m['lambda_q05']:.4g} med={m['lambda_median']:.4g} q95={m['lambda_q95']:.4g} {payload['elapsed']:.1f}s",flush=True)
        stab=[dict(a=i,b=j,**pangle(vecs[i],vecs[j])) for i in range(len(vecs)) for j in range(i+1,len(vecs))]; sm=dict(left_layer=l,right_layer=l+1,mean_eigenvalues=np.mean(np.stack(vals),axis=0).tolist(),std_eigenvalues=np.std(np.stack(vals),axis=0).tolist(),subspace_stability=stab); summaries.append(sm); (a.output_dir/f'layers_{l:02d}_{l+1:02d}_summary.json').write_text(json.dumps(sm,indent=2)); del L,R; gc.collect()
    with (a.output_dir/'metrics.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    out=dict(model_id=a.model_id,architecture=A,windows=windows,window_summaries=summaries,total_elapsed=time.time()-start,platform=platform.platform(),python=sys.version,torch=torch.__version__); (a.output_dir/'summary.json').write_text(json.dumps(out,indent=2)); print(json.dumps({k:out[k] for k in ('model_id','windows','total_elapsed')},indent=2))
if __name__=='__main__': main()
