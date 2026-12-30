"""Fits the 0.4.0 codec model and the comparator models on the 24 fitting people."""
from v4 import *; import time,resource
from facerelay_cpu.block.model import fit_model
from facerelay_cpu.renderer.portrait.learned import LearnedRenderer,features
B=np.load(Path(__file__).resolve().parents[1]/"facerelay_cpu/renderer/portrait/data/basis_v4.npz")["B"]; (ROOT/"work/m4").mkdir(exist_ok=True)
P=[person(c,i) for c,i in FIT4]; RES=[np.concatenate([q["x"] for q in p["clips"]])-p["R"] for p in P]; X=np.concatenate([np.concatenate([q["x"] for q in p["clips"]]) for p in P]); mean=X.mean(0); V=B.shape[1]//2
J=np.zeros((37,2*V)); J[:33]=B[:33]/np.r_[np.ones(31),30,30][:,None]
for k,c in enumerate(POLY): J[c]+=2*mean[c]*B[33+k]
off=np.mean([(lambda L0:(L0[SID]-L0[ST].mean(0))/np.linalg.norm(L0[33]-L0[263]))(p["L0"]) for p in P],0)   # mean vertex position about the pivot
J[33]=np.stack([off[:,1],-off[:,0]],-1).ravel()*np.pi/180; J[34]=np.tile([1,0],V); J[35]=np.tile([0,1],V); J[36]=off.ravel()
M=J@J.T/V; D=np.diag(np.r_[np.ones(31)/31,np.full(3,1/3/15**2),np.full(2,1/3/.25**2),1/3/.15**2]); np.savez(ROOT/"work/m4/metric.npz",M=M,D=D)
print("trace share by group (geometry): expression %.3f pose %.5f shift+scale %.3f"%tuple(np.array([np.trace(M[:31,:31]),np.trace(M[31:34,31:34]),np.trace(M[34:,34:])])/np.trace(M)))
Vx=np.mean([r.T@r/len(r) for r in RES],0)   # normalizing by what the motion actually contributes keeps both terms on one scale
W=lambda a:a*M/np.trace(M@Vx)+(1-a)*D/np.trace(D@Vx)
t=time.process_time(); m={}
for a in (0,.25,.5,.75): m[f"klt_dct_a{a}"]=fit_model(N37,RES,W(a))
t1=(time.process_time()-t)/4
for n,k in {"scalar_diff":dict(temporal="diff",spatial=False),"dct_only":dict(spatial=False),"klt_only":dict(temporal="none"),"klt_diff":dict(temporal="diff")}.items():
    for a in (0,.5): m[f"{n}_a{a}"]=fit_model(N37,RES,W(a),**k)
for n,v in m.items(): v.save(ROOT/f"work/m4/{n}.npz")
print(json.dumps(dict(people=len(P),frames=int(sum(map(len,RES))),fit_cpu_seconds_per_model=t1,ids={n:v.identifier.hex() for n,v in m.items()},rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
