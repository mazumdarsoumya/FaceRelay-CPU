"""Clean-channel rate and error, 48 unseen people. Every rate is counted from serialized datagrams."""
from cod4 import *; from dev4_geo_fn import verts; from facerelay_cpu.block.model import fit_model
k0,k1=int(sys.argv[1]),int(sys.argv[2])
# scheme from the three factors in the abstract of Trioux et al. 2025: K blendshapes by variance on the fitting people, b bits, every f-th frame, linear interpolation
P=[person(c,i) for c,i in FIT4]; RES=[np.concatenate([q["x"] for q in p["clips"]])-p["R"] for p in P]; var=np.mean([r[:,:31].var(0) for r in RES],0); order=np.argsort(-var); D=np.load(ROOT/"work/m4/metric.npz")["D"]
SUB={}
def sub(K,b,f):
    if (K,b,f) not in SUB:
        keep=np.r_[np.isin(np.arange(31),order[:K]),np.ones(6,bool)]; step=STEPS[2]; w=np.r_[np.full(31,(step*(2**b-1))**2),np.diag(D)[31:]/np.trace(D)]
        w[31:]*= (step/ (STEPS[2]))**2*1.0; 
        Vx=np.mean([r.T@r/len(r) for r in RES],0); w[31:]=np.diag(D)[31:]/np.trace(D@Vx)
        SUB[K,b,f]=(keep,fit_model(N37,[(r*keep)[::f] for r in RES],np.diag(w),temporal="diff",spatial=False))
    return SUB[K,b,f]
def reduced(x,det,fps,R,K,b,f):
    keep,m=sub(K,b,f); z=np.where(keep,x,R)[::f]; G={1:3,2:2,3:1}[f]; MODELS["tmp"]=m; r=code(z,det[::f],fps/f,R,"tmp",G,2); t=np.arange(len(x)); y=np.stack([np.interp(t,np.arange(len(z))*f,r["y"][:len(z),c]) for c in range(37)],1); r.update(y=y,x=x,n=len(x)); s=stat(r); q=8/(len(x)/fps)/1000; s["net"]=(r["size"].sum()+28*len(r["size"]))*q; s["pay"]=r["pay"].sum()*q; return s,y
rows=[]
for c,i in TEST4()[k0:k1]:
    x,det,fps,R=session4(c,i); p=person(c,i); L0=p["L0"]; off=(L0[SID]-L0[ST].mean(0))/np.linalg.norm(L0[33]-L0[263]); v0,_=verts(x,p,off)
    def add(m,s,st,y): 
        if y.shape[1]==34: y=np.c_[y,np.tile(R[34:],(len(y),1))]
        v,_=verts(y[:len(x)],p,off); rows.append(dict(id=i,m=m,s=s,frames=len(x),fps=fps,geom=np.linalg.norm(v-v0,axis=2).mean()*1000,**st))
    for n,k in (("V2.2",{}),("V2.2 no filter",dict(smoothing="none")),("V2.2 refresh",dict(intra_interval=1))): r=v22(x,fps,**k); add(n,0,stat(r),r["y"])
    from net import enc2
    r=enc2(x[:len(x)//3*3,:34],fps,R[:34]); r["n"]=len(r["x"]); q=stat(r); add("0.3.0",1,q,np.concatenate((r["y"],r["y"][-1:].repeat(len(x)-len(r["y"]),0))) if len(r["y"])<len(x) else r["y"])
    for m in ("klt_dct_a0.5","klt_dct_a0","dct_only_a0","dct_only_a0.5","klt_only_a0.5","scalar_diff_a0","scalar_diff_a0.5"):
        for s in range(7): r=code(x,det,fps,R,m,3,s); add(m,s,stat(r),r["y"])
    for G in (1,2,5): r=code(x,det,fps,R,"klt_dct_a0.5",G,2); add(f"klt_dct_a0.5 G{G}",2,stat(r),r["y"])
    r=code(x,det,fps,R,"klt_dct_a0.5",3,2,3); add("redundant",2,stat(r),r["y"])
    r=code(x[:,:]*np.r_[np.ones(34),0,0,0],det,fps,R*np.r_[np.ones(34),0,0,0],"klt_dct_a0.5",3,2); add("no shift or scale",2,stat(r),r["y"])
    for K in (10,16,31):
        for b in (4,5,6,7):
            for f in (1,2,3): s,y=reduced(x,det,fps,R,K,b,f); add(f"reduced K{K} b{b} f{f}",0,s,y)
    pd.DataFrame(rows).to_csv(ROOT/f"results/test4_codec_{k0}.csv",index=False)
print("done",len(rows))
