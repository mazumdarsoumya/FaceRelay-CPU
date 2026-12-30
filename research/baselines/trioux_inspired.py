"""Blendshape compression inspired by Trioux et al., ICME 2025. NOT a reproduction.

Only the abstract could be read: the open copy on HAL is behind a bot check, and the publisher's copy is paid. The abstract
names three factors: the number of transmitted blendshapes, their quantization, and the update rate with linear
interpolation at the receiver. Everything else is chosen here: blendshapes ranked by variance on the fitting people,
b-bit uniform quantization of [0,1], head controls at the study's scalar step, frame differences inside a block, the
study's arithmetic coder and 5-byte framing."""
from fap_inspired import *
from facerelay_cpu.block.model import fit_model
_T={}
def trioux_model(K,b,f):
    if (K,b,f) not in _T:
        if "RES" not in _T: _T["RES"]=residuals()
        RES=_T["RES"]; order=np.argsort(-np.mean([r[:,:31].var(0) for r in RES],0)); keep=np.r_[np.isin(np.arange(31),order[:K]),np.ones(6,bool)]; w=np.r_[np.full(31,(STEPS[2]*(2**b-1))**2),(scale_weights(RES)**2)[31:]]
        _T[K,b,f]=(keep,fit_model(N37,[(r*keep)[::f] for r in RES],np.diag(w),temporal="diff",spatial=False))
    return _T[K,b,f]
GROUP={1:3,2:2,3:1}                      # datagram lengths that keep the wait within 3 frames
GRID=[dict(K=K,b=b,f=f) for K in (10,16,31) for b in (3,4,5,6,7,8) for f in (1,2,3)]
def interpolate(z,n,f): t=np.arange(n); return np.stack([np.interp(t,np.arange(len(z))*f,z[:,c]) for c in range(z.shape[1])],1)
def code_trioux(x,det,fps,R,K,b,f):
    keep,m=trioux_model(K,b,f); MODELS["trioux"]=m; z=np.where(keep,x,R)[::f]; r=code(z,det[::f],fps/f,R,"trioux",GROUP[f],2); r.update(sampled=r["y"][:len(z)],y=interpolate(r["y"][:len(z)],len(x),f),x=x,n=len(x),every=f,I=1,fps=fps); return r
