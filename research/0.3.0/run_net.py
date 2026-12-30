"""E2: impairments. 20 seeds per condition, identity by identity. Replay verified against the real decoders for every identity and method."""
from net import *; import pandas as pd
cond={**{f"loss{int(l*100)}":dict(loss=l) for l in (0,.01,.02,.05,.10,.20)},**{f"jitter{j}":dict(jitter=j) for j in (10,20,50,100)},**{f"reorder{int(r*100)}":dict(reorder=r) for r in (.01,.05,.10)},
 "burst5":dict(loss=.05,burst_ms=200),"burst10":dict(loss=.10,burst_ms=200),"compound_mild":dict(loss=.01,jitter=20,reorder=.01),"compound_mid":dict(loss=.05,jitter=20,reorder=.01),"compound_hard":dict(loss=.10,jitter=50,reorder=.05,burst_ms=200)}
rows=[];ver=0
for corpus,I in (("grid",TESTA),("ravdess",TESTB)):
    for i in I:
        x,_,fps=session(corpus,i); R=refstate(corpus,i); v=enc1(x,fps); M={"V2.2":(v,.06),"V2.2 +80ms":(v,.14),"V2.2 intra1":(enc1(x,fps,intra_interval=1),.06),"FR":(enc2(x,fps,R),.06),"FR+R":(enc2(x,fps,R,red=3),.06)}
        for n,(r,p) in M.items():
            T=(np.arange(len(r["size"]))+1)*r["G"]/fps; assert verify(r,channel(T,np.random.default_rng(7),loss=.05,jitter=50,reorder=.05,fps=fps),p); ver+=1
            for c,(k,a) in enumerate(cond.items()):
                for s,o in enumerate(mean_loss(r,20,p,key=c,**a)): rows.append(dict(corpus=corpus,id=i,m=n,cond=k,seed=s,**o))
pd.DataFrame(rows).to_csv(ROOT/"results/net.csv",index=False); print("verified replays",ver,"trials",len(rows))
