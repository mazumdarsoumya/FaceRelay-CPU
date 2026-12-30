"""E5: perception cost against motion error. The landmarker really runs only on every k-th frame; the receiver interpolates linearly."""
from net import *; import pandas as pd
rows=[]
for i in TESTA:
    R=refstate("grid",i)
    for s,x,_,fps in clips("grid",i)[:5]:
        for k,G in ((1,3),(2,2),(3,1)):
            d=load("grid",i,s,"feat" if k==1 else f"feat{k}"); z=d["x"][:,IX].astype(float); n=len(z)//G*G; r=enc2(z[:n],fps/k,R,G=G); t=np.arange(len(x)); y=np.stack([np.interp(t,np.arange(n)*k,r["y"][:,c]) for c in range(34)],1); m=(n-1)*k+1
            e=err(y[:m],x[:m]); jaw=NAMES.index("jawOpen"); rows.append(dict(id=i,clip=s,stride=k,G=G,expr_mae=e[0],pose_mae=e[1],jaw_corr=float(np.corrcoef(y[:m,jaw],x[:m,jaw])[0,1]),transport_kbps=rates(r)["transport_kbps"],perception_ms_per_video_frame=float(d["ms"].sum()/len(x))))
d=pd.DataFrame(rows); d.to_csv(ROOT/"results/stride.csv",index=False); print(d.groupby("stride").mean(numeric_only=True).round(4))
