from recon import *; import pandas as pd
rows=[]
for i in SEL:
    prof=profile("grid",i); pr=refstate("grid",i)[NE:]
    for s,X,det,fps in clips("grid",i)[:3]:
        src=crop_landmarks(load("grid",i,s)["lm"].astype(float),prof)
        rel=replace(CFG,pose_relative=True)
        for k,(c,p) in {"profile_pose":(rel,None),"session_pose":(CFG,pr),"session_jaw2":(replace(CFG,jaw_gain=2.0),pr),"session_jaw2_mouth1.5":(replace(CFG,jaw_gain=2.0,mouth_gain=1.5),pr),"session_jaw2_pose.7":(replace(CFG,jaw_gain=2.0,pose_gain=.7),pr),"session_jaw2_pose1.4":(replace(CFG,jaw_gain=2.0,pose_gain=1.4),pr),"session_jaw2_blink1.3":(replace(CFG,jaw_gain=2.0,blink_response=1.3),pr)}.items():
            rows.append(dict(id=i,clip=s,m=k,**score(src,observe(render(prof,X,fps,c,pose_ref=p)[0],fps)[0])))
d=pd.DataFrame(rows); d.to_csv(ROOT/"work/dev_render2.csv"); print(d.groupby("m").mean(numeric_only=True).round(4).T.to_string())
