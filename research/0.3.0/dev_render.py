from recon import *; import pandas as pd
rows=[]
for i in SEL:
    prof=profile("grid",i); pr=refstate("grid",i)[NE:]
    for s,X,det,fps in clips("grid",i)[:3]:
        src=crop_landmarks(load("grid",i,s)["lm"].astype(float),prof)
        tests={"static":np.repeat(prof.texture[None],len(X),0),"v22":render(prof,X,fps)[0],"v22_relpose":render(prof,X,fps,pose_ref=pr)[0],
          "relpose_jaw1":render(prof,X,fps,replace(CFG,jaw_gain=1.0),pose_ref=pr)[0],"relpose_jaw2":render(prof,X,fps,replace(CFG,jaw_gain=2.0),pose_ref=pr)[0],"nopose":render(prof,X*np.r_[np.ones(NE),0,0,0],fps)[0]}
        for k,v in tests.items(): rows.append(dict(id=i,clip=s,m=k,**score(src,observe(v,fps)[0])))
d=pd.DataFrame(rows); d.to_csv(ROOT/"work/dev_render.csv"); print(d.groupby("m").mean(numeric_only=True).round(4).T)
