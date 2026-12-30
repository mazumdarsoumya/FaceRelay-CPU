from cod4 import *
B=np.load(ROOT/"work/basis4.npz")["B"]; V=B.shape[1]//2; rows=[]
def verts(x,p,off):
    from facerelay_cpu.renderer.portrait.learned import features
    d=(features(x,p["R"])@B).reshape(len(x),V,2)+off; s=np.exp(x[:,36]-p["R"][36]); a=-np.radians(x[:,33]-p["R"][33]); c,z=np.cos(a),np.sin(a)
    return np.stack([d[...,0]*c[:,None]-d[...,1]*z[:,None],d[...,0]*z[:,None]+d[...,1]*c[:,None]],-1)*s[:,None,None]+(x[:,34:36])[:,None], d
for c,i in SEL4:
    p=person(c,i); L0=p["L0"]; off=(L0[SID]-L0[ST].mean(0))/np.linalg.norm(L0[33]-L0[263]); x,det,fps,R=session4(c,i); v0,l0=verts(x,p,off)
    for m in ("klt_dct_a0.5","klt_dct_a0.25","klt_dct_a0","dct_only_a0","dct_only_a0.5","scalar_diff_a0","scalar_diff_a0.5"):
        for s in range(6):
            r=code(x,det,fps,R,m,3,s); v,l=verts(r["y"][:len(x)],p,off); rows.append(dict(id=i,m=m,s=s,geom=np.linalg.norm(v-v0,axis=2).mean()*1000,geom_local=np.linalg.norm(l-l0,axis=2).mean()*1000,**stat(r)))
d=pd.DataFrame(rows); d.to_csv(ROOT/"results/dev4_geo.csv",index=False); g=d.groupby(["m","s"],sort=False)[["net","pay","expr","geom","geom_local"]].mean()
def at(m,k,v): q=g.loc[m]; return float(np.exp(np.interp(np.log(v),np.log(q[k]),np.log(q.net))))
print("net kbps needed for a given error"); 
for k,vs in (("expr",(.0045,.006,.008)),("geom",(1,1.5,2)),("geom_local",(.5,.8,1.2))):
    for v in vs: print(k,v,{m:round(at(m,k,v),3) for m in g.index.levels[0]})
print(g.round(4).to_string())
