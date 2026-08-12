#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,gc,json,os,random,time
from pathlib import Path
import numpy as np, torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

def cfg_load(p):
    with open(p/'config.json',encoding='utf-8') as f:return json.load(f)
class TensorStore:
    def __init__(self,root):
        self.root=root;self.map={};idx=list(root.glob('*.safetensors.index.json'))
        if idx:
            with open(idx[0],encoding='utf-8') as f:self.map=json.load(f)['weight_map']
        else:
            for p in root.glob('*.safetensors'):
                with safe_open(p,framework='pt',device='cpu') as h:
                    for k in h.keys():self.map[k]=p.name
    def get(self,n):
        with safe_open(self.root/self.map[n],framework='pt',device='cpu') as h:return h.get_tensor(n).float().contiguous()
def names(s,l):
    for v,o in [(f'model.layers.{l}.self_attn.v_proj.weight',f'model.layers.{l}.self_attn.o_proj.weight'),(f'transformer.h.{l}.attn.v_proj.weight',f'transformer.h.{l}.attn.o_proj.weight')]:
        if v in s.map and o in s.map:return v,o
    raise KeyError(f'No separate v_proj/o_proj for layer {l}')
def factors(s,c,l):
    vn,on=names(s,l);Vw,Ow=s.get(vn),s.get(on);d=int(c['hidden_size']);hq=int(c['num_attention_heads']);hkv=int(c.get('num_key_value_heads',hq));r=int(c.get('head_dim',d//hq));g=hq//hkv
    if tuple(Vw.shape)!=(hkv*r,d):raise ValueError((vn,Vw.shape,(hkv*r,d)))
    if tuple(Ow.shape)!=(d,hq*r):raise ValueError((on,Ow.shape,(d,hq*r)))
    V=torch.stack([Vw[(q//g)*r:(q//g+1)*r] for q in range(hq)]);O=torch.stack([Ow[:,q*r:(q+1)*r] for q in range(hq)])
    return O,V
def probe(d,seed):return torch.randn(d,1,generator=torch.Generator().manual_seed(seed))
def path_features(left,right,T):
    O1,V1=left;O2,V2=right;h,d,r=O1.shape
    xh=torch.einsum('hdr,hrs->hds',O1,torch.einsum('hrd,ds->hrs',V1,T));X=torch.empty(h+1,d,1);X[0]=T;X[1:]=xh
    yh=torch.einsum('hdr,hirs->hids',O2,torch.einsum('hrd,ids->hirs',V2,X));Y=torch.empty(h+1,h+1,d,1);Y[0]=X;Y[1:]=yh
    return Y.reshape((h+1)**2,d)
def gram(F,d):
    M=(F@F.T/d).double().numpy();return(M+M.T)/2
def signed_permutation(f,g):
    O,V=f;h,d,r=O.shape;Oo=torch.empty_like(O);Vo=torch.empty_like(V)
    for k in range(h):
        p=torch.randperm(d,generator=g);inv=torch.empty_like(p);inv[p]=torch.arange(d);sgn=torch.where(torch.rand(d,generator=g)<.5,-1.0,1.0)
        Oo[k]=(sgn[:,None]*O[k])[inv];Vo[k]=(V[k]*sgn[None,:])[:,p]
    return Oo,Vo
def reference(left,right,T,d,n,seed):
    mats=[]
    for z in range(n):
        g=torch.Generator().manual_seed(seed+104729*z);nl=signed_permutation(left,g);nr=signed_permutation(right,g);mats.append(gram(path_features(nl,nr,T),d));del nl,nr;gc.collect()
    R=np.mean(mats,axis=0);return(R+R.T)/2
def generalized(M,R,tol=1e-7,ridge=1e-8):
    diag=np.diag(R);pos=diag[diag>0];floor=max((np.median(pos)*1e-12 if len(pos) else 1e-12),1e-30);sc=1/np.sqrt(np.maximum(diag,floor));D=np.diag(sc)
    A=D@M@D;B=D@R@D;A=(A+A.T)/2;B=(B+B.T)/2;B+=ridge*max(np.trace(B)/len(B),1.0)*np.eye(len(B))
    e,U=np.linalg.eigh(B);keep=e>tol*max(e[-1],1e-30);W=U[:,keep]/np.sqrt(e[keep])[None,:];C=W.T@A@W;C=(C+C.T)/2
    lam,Q=np.linalg.eigh(C);lam=np.maximum(lam,0);vec=D@W@Q;vec/=np.linalg.norm(vec,axis=0,keepdims=True).clip(min=1e-30)
    return lam,vec,int(keep.sum()),float(e[keep].max()/e[keep].min())
def labels(h):return['I' if i==j==0 else(f'L{i}' if j==0 else(f'R{j}' if i==0 else f'R{j}oL{i}')) for j in range(h+1) for i in range(h+1)]
def metrics(lam):
    x=np.clip(lam,1e-15,None);lx=np.log(x);o={'n':len(x),'min':x.min(),'q01':np.quantile(x,.01),'q05':np.quantile(x,.05),'q10':np.quantile(x,.1),'q25':np.quantile(x,.25),'median':np.median(x),'q75':np.quantile(x,.75),'q90':np.quantile(x,.9),'q95':np.quantile(x,.95),'max':x.max(),'log_rms':np.sqrt(np.mean(lx*lx)),'frac_lt_025':np.mean(x<.25),'frac_lt_05':np.mean(x<.5),'frac_gt_2':np.mean(x>2)};return{k:float(v)for k,v in o.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='Qwen/Qwen3-0.6B');p.add_argument('--out',default='results');p.add_argument('--windows',default='6,13,20');p.add_argument('--probes',type=int,default=2);p.add_argument('--nulls',type=int,default=8);p.add_argument('--seed',type=int,default=20260812);a=p.parse_args()
    torch.set_grad_enabled(False);torch.set_num_threads(min(4,os.cpu_count()or 1));random.seed(a.seed);np.random.seed(a.seed);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    root=Path(snapshot_download(a.model,allow_patterns=['config.json','model*.safetensors','*.safetensors.index.json']));c=cfg_load(root);s=TensorStore(root);d=int(c['hidden_size']);h=int(c['num_attention_heads']);labs=labels(h);rows=[];full=[]
    for l in[int(x)for x in a.windows.split(',')]:
        t0=time.time();left=factors(s,c,l);right=factors(s,c,l+1)
        for q in range(a.probes):
            sd=a.seed+10007*l+1000003*q;T=probe(d,sd);M=gram(path_features(left,right,T),d);R=reference(left,right,T,d,a.nulls,sd+99991);lam,vec,rr,cond=generalized(M,R);met=metrics(lam);rel=[]
            for k in range(min(5,len(lam))):
                idx=np.argsort(np.abs(vec[:,k]))[::-1][:12];rel.append({'lambda':float(lam[k]),'terms':[{'path':labs[i],'coef':float(vec[i,k])}for i in idx]})
            row={'model':a.model,'layer_left':l,'layer_right':l+1,'probe':q,'reference_rank':rr,'reference_condition':cond,**met};rows.append(row);full.append({**row,'eigenvalues':lam.tolist(),'relations':rel});print(json.dumps(row),flush=True)
        print(f'window {l}->{l+1}: {time.time()-t0:.1f}s',flush=True);del left,right;gc.collect()
    with open(out/'raw.json','w')as f:json.dump({'model':a.model,'config':c,'runs':full,'null':'independent signed-permutation conjugacy orbit'},f,indent=2)
    with open(out/'metrics.csv','w',newline='')as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    keys=[k for k in metrics(np.ones(2))if k!='n'];agg={k:float(np.mean([r[k]for r in rows]))for k in keys}
    with open(out/'summary.json','w')as f:json.dump({'model':a.model,'config':c,'aggregate':agg,'runs':len(rows)},f,indent=2)
if __name__=='__main__':main()
