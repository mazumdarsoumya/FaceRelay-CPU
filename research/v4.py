"""0.4.0 study: people, 37-control states, and the learned deformation basis."""
import sys; sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
from facerelay_cpu.renderer.portrait.topology import SELECTED_IDS
from facerelay_cpu.evaluation.metrics import STABLE_IDS
SID=np.array(SELECTED_IDS); ST=np.array(STABLE_IDS)
FIT4=[("grid",f"s{i:02d}") for i in range(1,13)]+[("ravdess",f"a{i:02d}") for i in range(1,13)]
SEL4=[("grid",i) for i in TESTA]+[("ravdess",f"a{i:02d}") for i in range(13,25)]
def TEST4(): return [("crema",m["id"]) for m in json.loads((ROOT/"data/manifest_crema.json").read_text())]
N37=NAMES+["shiftX","shiftY","logScale"]
def rigid(L,L0):
    """similarity of the seven stable points: translation of their centroid in reference eye distances, log scale, in-plane angle"""
    a=L0[ST]-L0[ST].mean(0); iod=np.linalg.norm(L0[33]-L0[263]); c=L[:,ST].mean(1); b=L[:,ST]-c[:,None]
    n=(a**2).sum(); re=(b*a).sum((1,2))/n; im=(b[...,1]*a[:,0]-b[...,0]*a[:,1]).sum(1)/n
    return np.c_[(c-L0[ST].mean(0))/iod,np.log(np.hypot(re,im))],np.arctan2(im,re)
def reference(c,i):
    d=load(c,i,files(c,i)[0]); k=REFFRAME.get((c,i),0); return d["x"][k,IX].astype(float),d["lm"][k].astype(float)
def hold(g):
    """undetected frames keep the last known head shift and scale, as the extractor does for the other controls"""
    ok=np.isfinite(g[:,0]); k=np.maximum.accumulate(np.where(ok,np.arange(len(g)),-1)); return np.where(k[:,None]>=0,g[np.maximum(k,0)],0.)
def person(c,i,maxclips=None):
    R,L0=reference(c,i); out=[]
    for s in files(c,i)[1:][:maxclips]:
        d=load(c,i,s)
        if len(d["x"])<50 or not d["det"].any(): continue
        L=d["lm"].astype(float); g,th=rigid(L,L0); g=hold(g); out.append(dict(clip=s,x=np.c_[d["x"][:,IX].astype(float),g],L=L,det=d["det"],fps=float(d["fps"])))
    return dict(R=np.r_[R,0,0,0],L0=L0,clips=out,id=i,corpus=c)
def local(L,L0):
    """mesh vertices in the reference pose frame (similarity removed), minus reference, in eye distances"""
    iod=np.linalg.norm(L0[33]-L0[263]); o=[]
    a=L0[ST]-L0[ST].mean(0); n=(a**2).sum()
    c=L[:,ST].mean(1); b=L[:,ST]-c[:,None]; re=(b*a).sum((1,2))/n; im=(b[...,1]*a[:,0]-b[...,0]*a[:,1]).sum(1)/n; s2=re**2+im**2
    q=L[:,SID]-c[:,None]; x=(q[...,0]*re[:,None]+q[...,1]*im[:,None])/s2[:,None]; y=(q[...,1]*re[:,None]-q[...,0]*im[:,None])/s2[:,None]
    return (np.stack([x,y],-1)+L0[ST].mean(0)-L0[SID])/iod
POLY=[NAMES.index(n) for n in ("eyeBlinkLeft","eyeBlinkRight","jawOpen")]
def features(x,R):
    """local controls relative to the reference (roll excluded: it is rigid) plus squares of blink and jaw"""
    d=x[:,:33]-R[:33]; d=d/np.r_[np.ones(NE),30,30]; return np.c_[d,x[:,POLY]**2-R[POLY]**2]
