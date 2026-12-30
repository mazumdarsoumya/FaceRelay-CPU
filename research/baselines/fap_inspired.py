"""MPEG-4 FAP-inspired predictive coder. A literature-inspired baseline, not a conforming FBA stream.

Taken from the published description of the low-delay FAP mode (Tekalp and Ostermann, 2000): each parameter is predicted
from its previously decoded value, the prediction error is quantized with a per-parameter step times one global factor,
and the result is arithmetically coded with one probability model per parameter; the first set is coded without prediction.

Changed here, and why:
- the 37 controls of this study replace the 68 FAPs, so that every coder carries the same motion;
- fitted static tables replace adaptive ones, which would lose synchrony at the first lost datagram;
- intra blocks repeat every I blocks, because the standard leaves refresh to the encoder and a lossy channel needs it;
- G frames share a datagram, with the 5-byte framing used for every coder, so that header cost is equal.
"""
import sys; from pathlib import Path; sys.path[:0]=[str(Path(__file__).resolve().parents[1])]
from cod4 import *
from facerelay_cpu.block.codec import Datagram,SessionHeader
from facerelay_cpu.block.model import SCALES,laplacian_tables
from facerelay_cpu.block.rangecoder import Encoder,Decoder
from facerelay_cpu.errors import CodecError
LO=np.array([c.minimum for c in CH37]); HI=np.array([c.maximum for c in CH37]); TAB=[list(map(int,r)) for r in laplacian_tables()]
def residuals(): return [np.concatenate([q["x"] for q in p["clips"]])-p["R"] for p in (person(c,i) for c,i in FIT4)]
def scale_weights(RES):
    """diagonal metric of the study: one step per control, set by its range group and its share of motion. Also used by the scalar comparator."""
    D=np.diag(np.load(ROOT/"work/m4/metric.npz")["D"]); V=np.mean([(r**2).mean(0) for r in RES],0); return np.sqrt(D/(D*V).sum())
def classes(scale): return np.abs(np.log(np.maximum(scale,1e-9))[...,None]-np.log(SCALES)).argmin(-1).astype(np.uint8)
class PredictiveModel:
    """tokens q=round((x-ref) A / step); residual reconstructed as q step B. Class tables for intra values and for differences."""
    def __init__(s,A,B,intra,inter): s.A,s.B,s.intra,s.inter=A,B,intra,inter; s.k=A.shape[1]
    @classmethod
    def fit(cls,A,B,RES):
        Q=[[np.rint(r@A/d) for r in RES] for d in STEPS]; return cls(A,B,classes(np.array([np.abs(np.concatenate(q)).mean(0) for q in Q])),classes(np.array([np.abs(np.concatenate([np.diff(z,axis=0) for z in q])).mean(0) for q in Q])))
    def save(s,p): np.savez_compressed(p,A=s.A,B=s.B,intra=s.intra,inter=s.inter)
    @classmethod
    def load(cls,p): d=np.load(p); return cls(d["A"],d["B"],d["intra"],d["inter"])
class PredictiveEncoder:
    def __init__(s,m,G,step,ref,I): s.m,s.G,s.step,s.I=m,G,step,I; s.ref=SessionHeader.dequantize(SessionHeader.quantize(ref,CH37),CH37); s.b=0; s.prev=None
    def encode(s,x,det):
        q=np.rint((np.clip(x,LO,HI)-s.ref)@s.m.A/STEPS[s.step]).astype(int); intra=s.b%s.I==0; d=np.diff(np.concatenate((np.zeros((1,s.m.k),int) if intra else s.prev[None],q)),axis=0); e=Encoder()
        for t,row in enumerate(d):
            c=(s.m.intra if intra and t==0 else s.m.inter)[s.step]
            for v,k in zip(row.tolist(),c): e.symbol(v,TAB[k])
        s.prev=q[-1]; p=Datagram(s.b,s.step,False,sum(1<<i for i,z in enumerate(det) if z),e.finish()).to_bytes(s.G); s.b+=1; return p
class PredictiveReceiver:
    """Keeps every datagram that arrives, also late ones, and plays block b if the chain back to its intra block is complete."""
    def __init__(s,m,G,step,ref,I): s.m,s.G,s.step,s.I=m,G,step,I; s.ref=SessionHeader.dequantize(SessionHeader.quantize(ref,CH37),CH37); s.raw={}; s.end={}; s.next=0; s.last=s.ref.copy()
    def push(s,data):
        try: p=Datagram.from_bytes(data,s.G,s.next)
        except CodecError: return False
        s.raw[p.block]=p.body; return True
    def _tokens(s,b):
        intra=b%s.I==0
        if b not in s.raw: return None
        if intra: prev=np.zeros(s.m.k,int)
        else:
            if b-1 not in s.end and s._tokens(b-1) is None: return None
            prev=s.end[b-1]
        d=Decoder(s.raw[b]); r=np.array([[d.symbol(TAB[k]) for k in (s.m.intra if intra and t==0 else s.m.inter)[s.step]] for t in range(s.G)]); q=np.cumsum(r,0)+prev; s.end[b]=q[-1]; return q
    def play(s):
        q=s._tokens(s.next); s.next+=1
        if q is None: return np.repeat(s.last[None],s.G,0),False
        y=np.clip(q*STEPS[s.step]@s.m.B+s.ref,LO,HI); s.last=y[-1]; return y,True
def run(m,x,det,fps,R,G,step,I):
    """codes a session; the reconstruction comes from the receiver that reads the bytes"""
    n=len(x); pad=-n%G; X=np.concatenate((x,np.repeat(x[-1:],pad,0))); K=np.concatenate((det,np.repeat(det[-1:],pad))); e=PredictiveEncoder(m,G,step,R,I); d=PredictiveReceiver(m,G,step,R,I); P=[];Y=[]
    for b in range(len(X)//G): P.append(e.encode(X[b*G:b*G+G],K[b*G:b*G+G])); d.push(P[-1]); y,ok=d.play(); assert ok; Y.append(y)
    s=np.array([len(p) for p in P]); return dict(pk=P,y=np.concatenate(Y),n=n,size=s,pay=s-5,G=G,fps=fps,x=x,ref=e.ref,I=I,every=1)
_M={}
def fap_model():
    if "m" not in _M:
        p=ROOT/"work/m4/fap_inspired.npz"
        if not p.exists(): RES=residuals(); w=scale_weights(RES); PredictiveModel.fit(np.diag(w),np.diag(1/w),RES).save(p)
        _M["m"]=PredictiveModel.load(p)
    return _M["m"]
GRID=[dict(G=G,step=s,I=I) for G in (2,3) for s in range(7) for I in (1,3,10)]
def code_fap(x,det,fps,R,G,step,I): return run(fap_model(),x,det,fps,R,G,step,I)
