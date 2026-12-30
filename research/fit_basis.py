from v4 import *; import time
def xy(P):
    F=[];Y=[];w=[]
    for c,i in P:
        p=person(c,i)
        for q in p["clips"]: ok=np.isfinite(q["L"][:,0,0]); F.append(features(q["x"][ok],p["R"])); Y.append(local(q["L"][ok],p["L0"]).reshape(ok.sum(),-1))
        n=sum(len(f) for f in F)-sum(len(k) for k in w); w.append(np.full(n,1/n))
    return np.concatenate(F),np.concatenate(Y),np.concatenate(w)
F,Y,w=xy(FIT4); Fs,Ys,ws=xy(SEL4); print("fit frames",len(F),"selection",len(Fs))
G={"all":slice(None)}; pos={int(v):k for k,v in enumerate(SID)}
from facerelay_cpu.renderer.portrait.topology import REGIONS
def ap(Y,L0off,u,l): return None
def ridge(F,Y,w,lam): return np.linalg.solve((F*w[:,None]).T@F+lam*np.eye(F.shape[1]),(F*w[:,None]).T@Y)
def e(Y,P,w): return float((np.linalg.norm((Y-P).reshape(len(Y),-1,2),axis=2).mean(1)*w).sum()/w.sum()*100)
print("no motion, selection error % eye distance",round(e(Ys,0*Ys,ws),3))
best=None
for lam in (1e-3,1e-2,.03,.1,.3,1,3):
    for lin in (0,1):
        A=F[:,:33] if lin else F; As=Fs[:,:33] if lin else Fs; t=time.process_time(); B=ridge(A,Y,w,lam); t=time.process_time()-t; r=e(Ys,As@B,ws); print("lam",lam,"linear" if lin else "with squares",round(r,4),f"{t:.2f}s cpu")
        if not lin and (best is None or r<best[0]): best=(r,lam,B)
np.savez(ROOT/"work/basis4.npz",B=best[2],lam=best[1]); print("chosen",best[:2])
