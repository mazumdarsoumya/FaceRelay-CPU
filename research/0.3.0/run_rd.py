"""E1: clean rate-distortion on held-out identities, plus ablations. Real serialized bytes."""
from net import *; import pandas as pd
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile; from facerelay_cpu.renderer.portrait.geometry import SemanticGeometry; from facerelay_cpu.renderer.portrait.config import PortraitConfig
a0=BlockModel.load(ROOT/"work/model_alpha0.npz"); C={}
for n,k in {"RAW float32":dict(coding="raw",entropy="none",smoothing="none"),"Full state":dict(coding="full",entropy="none"),"Delta, no entropy":dict(entropy="none"),"V2.2":{},"V2.2 no filter":dict(smoothing="none"),"V2.2 intra 3":dict(intra_interval=3),"V2.2 intra 1":dict(intra_interval=1)}.items(): C[n]=(1,k)
for b,p in ((4,6),(5,6),(7,8),(8,8)): C[f"V2.2 q{b}/{p}"]=(1,dict(quant_bits=b,pose_bits=p))
for G in (1,2,3,5):
    for s in range(7): C[f"FR G{G} s{s}"]=(2,dict(G=G,step=s))
for s in (1,): C["FR+R"]=(2,dict(G=3,step=1,red=3))
for s in range(6): C[f"FR nogeo s{s}"]=(2,dict(G=3,step=s,model=a0))
for s in (1,2,4): C[f"FR noref s{s}"]=(2,dict(G=3,step=s,ref="zero"))
rows=[]
for corpus,I in (("grid",TESTA),("ravdess",TESTB)):
    for i in I:
        x,_,fps=session(corpus,i); R=refstate(corpus,i); prof=ReferenceProfile.load(ROOT/f"work/profiles/{corpus}_{i}.npz"); g=SemanticGeometry(prof,PortraitConfig(width=256,height=256,jaw_gain=2.0)); N=prof.metadata["face_vertex_count"]; iod=np.linalg.norm(prof.vertices[prof.groups["eye_left_upper"][0],:2]-prof.vertices[prof.groups["eye_right_upper"][-1],:2])
        V=lambda z:g.target(dict(zip(NAMES,z-np.r_[np.zeros(NE),R[NE:]])))[0][:N,:2]/iod
        T=range(0,len(x)//15*15,25 if corpus=="grid" else 10); base={t:V(x[t]) for t in T}
        for n,(k,c) in C.items():
            c=dict(c); ref=c.pop("ref",None); r=enc1(x,fps,**c) if k==1 else enc2(x,fps,np.zeros(34) if ref else R,**c); e=err(r["y"],r["x"])
            m=np.mean([np.linalg.norm(V(r["y"][t])-base[t],axis=1).mean() for t in T if t<len(r["y"])])
            dv=np.abs(np.diff(r["y"],axis=0)-np.diff(r["x"],axis=0))[:,:NE].mean()*fps; rm=np.sqrt(((r["y"]-r["x"])[:,:NE]**2).mean())
            rows.append(dict(corpus=corpus,id=i,m=n,frames=len(r["x"]),fps=fps,expr_mae=e[0],expr_rmse=rm,pose_mae=e[1],mesh=m,deriv=dv,**rates(r),ideal_payload_bytes=int(r["pay"].sum())))
pd.DataFrame(rows).to_csv(ROOT/"results/rd.csv",index=False)
