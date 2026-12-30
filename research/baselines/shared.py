"""Measurement shared by every motion coder: bytes, errors, waiting time, and the loss replay."""
from trioux_inspired import *; from pca_codec import code_pca,pca_model; import pca_codec,fap_inspired,trioux_inspired
from facerelay_cpu.renderer.portrait.learned import features as feat
BASIS=np.load(__import__("inspect").getfile(BlockModel).rsplit("/",2)[0]+"/renderer/portrait/data/basis_v4.npz")["B"]; NV=BASIS.shape[1]//2
def code_ours(x,det,fps,R,step=2,G=3): r=code(x,det,fps,R,"klt_dct_a0.5",G,step); r.update(I=1,every=1); return r
CODERS={"FaceRelay":code_ours,"FAP":code_fap,"PCA":code_pca,"Trioux":code_trioux}
def wait(r): return r["G"]*r["every"]-1                 # frames between capture of a block's first frame and its last needed sample
def geometry(L0): return (L0[SID]-L0[ST].mean(0))/np.linalg.norm(L0[33]-L0[263])
def verts(x,R,off):
    d=(feat(x,R)@BASIS).reshape(len(x),NV,2)+off; s=np.exp(x[:,36]-R[36]); a=-np.radians(x[:,33]-R[33]); c,z=np.cos(a),np.sin(a); return np.stack([d[...,0]*c[:,None]-d[...,1]*z[:,None],d[...,0]*z[:,None]+d[...,1]*c[:,None]],-1)*s[:,None,None]+(x[:,34:36])[:,None]
def measure(r,R=None,off=None,v0=None):
    n=r["n"]; k=8/(n/r["fps"])/1000; e=np.abs(r["y"][:n]-r["x"]); o=dict(payload=r["pay"].sum()*k,framed=r["size"].sum()*k,net=(r["size"].sum()+28*len(r["size"]))*k,packets=len(r["size"])/(n/r["fps"]),expr=e[:,:31].mean(),pose=e[:,31:34].mean(),wait=wait(r))
    if v0 is not None: o["mesh"]=np.linalg.norm(verts(r["y"][:n],R,off)-v0,axis=2).mean()
    return o
def playable(r,delay,budget):
    """delay in seconds per datagram. A block plays if every datagram back to its intra block is there at its playout time."""
    f=r["fps"]; G=r["G"]*r["every"]; N=len(delay); margin=budget/1000-wait(r)/f
    if margin<-1e-9: return None
    send=(np.arange(N)*G+(r["G"]-1)*r["every"])/f; arr=send+delay; ok=np.zeros(N,bool)
    # interpolated coders also need the first sample of the next block, which is why wait() exceeds the block itself
    play=np.arange(N)*G/f+wait(r)/f+margin
    for b in range(N): ok[b]=arr[b//r["I"]*r["I"]:b+1].max()<=play[b]+1e-9
    return ok
def sends(r): return (np.arange(len(r["size"]))*r["G"]*r["every"]+(r["G"]-1)*r["every"])/r["fps"]
def replay(r,ok):
    """states shown and frames concealed, holding the last state"""
    Z=r.get("sampled",r["y"]); G=r["G"]; m=len(Z); bad=np.repeat(~ok,G)[:m]; k=np.maximum.accumulate(np.where(bad,-1,np.arange(m))); z=np.where(k[:,None]>=0,Z[np.maximum(k,0)],r["ref"]); n=r["n"]
    if r["every"]==1: return z[:n],bad[:n]
    f=r["every"]; a=np.arange(n)//f; c=np.minimum(a+(np.arange(n)%f>0),m-1); return interpolate(z,n,f),bad[a]|bad[c]
COND=dict(clean=(0,0,0,0),loss5=(.05,0,0,0),burst5=(.05,100,0,0),jitter100=(0,0,100,0),reorder=(0,0,0,.05),mixed=(.05,100,60,.05)); BUDGETS=(110,140,200)
def trace(ms,loss,burst,jit,reord,rng):
    """loss state and extra delay for every millisecond; each coder reads it at its own send times"""
    lost=np.zeros(ms,bool)
    if burst and loss:
        t=0;bad=rng.random()<loss
        while t<ms: d=max(1,int(rng.exponential(burst if bad else burst*(1-loss)/loss))); lost[t:t+d]=bad; t+=d; bad=not bad
    elif loss: lost=rng.random(ms)<loss
    d=rng.uniform(0,jit,ms)/1000 if jit else np.zeros(ms)
    if reord: d=d+np.where(rng.random(ms)<reord,rng.uniform(.034,.1,ms),0)
    return np.where(lost,np.inf,d)
def runs(bad,fps):
    c=np.diff(np.r_[0,bad.astype(int),0]); return (np.flatnonzero(c==-1)-np.flatnonzero(c==1))/fps*1000
