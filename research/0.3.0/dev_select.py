from net import *; import pandas as pd
S={i:session("grid",i) for i in SEL}; R={i:refstate("grid",i) for i in SEL}; a0=BlockModel.load(ROOT/"work/model_alpha0.npz")
conf={"V2.2":dict(k=1),"V2.2 nofilter":dict(k=1,smoothing="none"),"V2.2 intra5":dict(k=1,intra_interval=5),"V2.2 intra1":dict(k=1,intra_interval=1)}
for G in (1,2,3,5):
    for st in (0,1,2,4): conf[f"FR G{G} s{st}"]=dict(k=2,G=G,step=st)
for red in (2,3,4): 
    for G in (1,3): conf[f"FR G{G} s1 red{red}"]=dict(k=2,G=G,step=1,red=red)
rows=[]
for n,c in conf.items():
    c=dict(c); k=c.pop("k")
    for i in SEL:
        x,_,fps=S[i]; r=enc1(x,fps,**c) if k==1 else enc2(x,fps,R[i],**c)
        if i==SEL[0]: T=(np.arange(len(r["size"]))+1)*r["G"]/fps; assert all(verify(r,channel(T,np.random.default_rng(q),loss=.05,jitter=30,reorder=.02)) for q in range(2)),n
        e=err(r["y"],r["x"]); o=pd.DataFrame(mean_loss(r,10,loss=.05)).mean(); rows.append(dict(m=n,expr=e[0],pose=e[1],**rates(r),conc5=o.concealed,rep5=o.repaired,expr5=o.expr_mae,pose5=o.pose_mae,out5=o.outage_ms))
d=pd.DataFrame(rows).groupby("m",sort=False).mean(); d.to_csv(ROOT/"work/dev_select.csv"); print(d.round(4).to_string())
