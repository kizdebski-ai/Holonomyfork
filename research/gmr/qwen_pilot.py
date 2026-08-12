#!/usr/bin/env python3
import argparse, gc, json, math, time
from pathlib import Path
import numpy as np
from scipy.fft import dct
from huggingface_hub import snapshot_download
from safetensors import safe_open


def load_tensor(model_dir, name):
    idx=list(Path(model_dir).glob('*.safetensors.index.json'))
    if idx:
        wm=json.loads(idx[0].read_text())['weight_map']; file=Path(model_dir)/wm[name]
    else:
        file=next(Path(model_dir).glob('*.safetensors'))
    with safe_open(file,framework='np') as f:
        return np.asarray(f.get_tensor(name),dtype=np.float32).copy()


def factors(model_dir, cfg, layer):
    d=cfg['hidden_size']; h=cfg['num_attention_heads']; hk=cfg.get('num_key_value_heads',h); r=cfg.get('head_dim',d//h)
    base=f'model.layers.{layer}.self_attn'
    V0=load_tensor(model_dir,f'{base}.v_proj.weight'); O0=load_tensor(model_dir,f'{base}.o_proj.weight')
    if V0.shape==(d,hk*r): V0=V0.T
    if O0.shape==(h*r,d): O0=O0.T
    V=np.empty((h,r,d),np.float32); O=np.empty((h,d,r),np.float32); group=h//hk
    for q in range(h):
        k=q//group; V[q]=V0[k*r:(k+1)*r]; O[q]=O0[:,q*r:(q+1)*r]
    return O,V


def probe(d,s,seed):
    return np.random.default_rng(seed).standard_normal((d,s),dtype=np.float32)/math.sqrt(s)


def paths(left,right,T):
    O1,V1=left; O2,V2=right; h,d,r=O1.shape; s=T.shape[1]
    Xh=np.einsum('hdr,hrs->hds',O1,np.einsum('hrd,ds->hrs',V1,T,optimize=True),optimize=True)
    X=np.empty((h+1,d,s),np.float32); X[0]=T; X[1:]=Xh
    Yh=np.einsum('hdr,hirs->hids',O2,np.einsum('hrd,ids->hirs',V2,X,optimize=True),optimize=True)
    Y=np.empty((h+1,h+1,d,s),np.float32); Y[0]=X; Y[1:]=Yh
    return Y.reshape((h+1)**2,d*s)


def gram(F,d):
    F=F.astype(np.float64,copy=False); M=F@F.T/d; return (M+M.T)/2


def mix_params(d,rounds,rng):
    return [(rng.choice(np.array([-1.,1.],np.float32),d),rng.permutation(d)) for _ in range(rounds)]


def qleft(X,params):
    Y=X.astype(np.float32,copy=False)
    for signs,perm in params:
        Y=dct((Y*signs[:,None])[perm],type=2,norm='ortho',axis=0).astype(np.float32,copy=False)
    return Y


def conjugate(fac,rng,rounds):
    O,V=fac; h,d,r=O.shape; Oo=np.empty_like(O); Vo=np.empty_like(V)
    for k in range(h):
        p=mix_params(d,rounds,rng); Oo[k]=qleft(O[k],p); Vo[k]=qleft(V[k].T,p).T
    return Oo,Vo


def reference(left,right,T,d,n,rounds,seed):
    mats=[]
    for i in range(n):
        rng=np.random.default_rng(seed+104729*(i+1)); nl=conjugate(left,rng,rounds); nr=conjugate(right,rng,rounds)
        mats.append(gram(paths(nl,nr,T),d)); del nl,nr; gc.collect()
    R=np.mean(np.stack(mats),axis=0); return (R+R.T)/2


def spectrum(M,R,tol=1e-8,ridge=1e-9):
    n=len(M); diag=np.diag(R); pos=diag[diag>0]; floor=(np.median(pos)*1e-12 if len(pos) else 1e-12)
    s=1/np.sqrt(np.maximum(diag,floor)); Mp=(s[:,None]*M)*s[None,:]; Rp=(s[:,None]*R)*s[None,:]
    er,Ur=np.linalg.eigh((Rp+Rp.T)/2+ridge*np.eye(n)); keep=er>tol*max(er[-1],1e-30)
    W=Ur[:,keep]/np.sqrt(er[keep])[None,:]; C=W.T@((Mp+Mp.T)/2)@W; vals=np.maximum(np.linalg.eigvalsh((C+C.T)/2),0)
    return vals,int(keep.sum()),float(er[keep].max()/er[keep].min())


def metrics(vals):
    x=np.clip(vals,1e-12,None); z=np.log(x)
    out={'n':len(x),'min':float(x.min()),'median':float(np.median(x)),'mean':float(x.mean()),'max':float(x.max()),'log_rms':float(np.sqrt(np.mean(z*z)))}
    for q in [.01,.05,.1,.25,.75,.9,.95,.99]: out[f'q{int(q*100):02d}']=float(np.quantile(x,q))
    for t in [.1,.25,.5,.75]: out[f'below_{t}']=float(np.mean(x<t))
    for t in [1.5,2,4]: out[f'above_{t}']=float(np.mean(x>t))
    return out


def main():
    p=argparse.ArgumentParser(); p.add_argument('--model-id',default='Qwen/Qwen3-0.6B'); p.add_argument('--output',type=Path,default=Path('out'))
    p.add_argument('--windows',default='0,13,26'); p.add_argument('--probe-dim',type=int,default=3); p.add_argument('--null-samples',type=int,default=3); p.add_argument('--mix-rounds',type=int,default=2); p.add_argument('--seed',type=int,default=20260812)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True); start=time.time()
    md=Path(snapshot_download(a.model_id,allow_patterns=['config.json','model*.safetensors','*.safetensors.index.json']))
    cfg=json.loads((md/'config.json').read_text()); d=cfg['hidden_size']; h=cfg['num_attention_heads']; windows=[int(x) for x in a.windows.split(',')]
    results=[]
    for l in windows:
        st=time.time(); left=factors(md,cfg,l); right=factors(md,cfg,l+1); T=probe(d,a.probe_dim,a.seed+l)
        M=gram(paths(left,right,T),d); R=reference(left,right,T,d,a.null_samples,a.mix_rounds,a.seed+99991+l)
        vals,rank,cond=spectrum(M,R); m=metrics(vals); m.update({'left_layer':l,'right_layer':l+1,'reference_rank':rank,'reference_condition':cond,'seconds':time.time()-st})
        results.append(m); np.savez_compressed(a.output/f'window_{l:03d}.npz',M=M,R=R,eigenvalues=vals)
        print(json.dumps(m),flush=True); del left,right,T,M,R; gc.collect()
    keys=sorted({k for r in results for k in r}); summary={k:{'mean':float(np.mean([r[k] for r in results if k in r])),'std':float(np.std([r[k] for r in results if k in r]))} for k in keys if isinstance(results[0].get(k), (int,float))}
    payload={'model_id':a.model_id,'architecture':{k:cfg.get(k) for k in ['model_type','hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim']},'windows':windows,'settings':vars(a)|{'output':str(a.output)},'results':results,'summary':summary,'elapsed_seconds':time.time()-start,'note':'Structured DCT/sign/permutation orthogonal orbit-null; not exact Haar.'}
    (a.output/'summary.json').write_text(json.dumps(payload,indent=2)); print(json.dumps(payload,indent=2))

if __name__=='__main__': main()
