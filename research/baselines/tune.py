"""Chooses one setting per coder on the 33 selection people, by the rule in research/protocols/PROTOCOL_EXTERNAL_BASELINES.md. No CREMA-D file is opened.
usage: tune.py CODER... for each coder, then tune.py choose"""
from shared import *
LIMIT=dict(expr=0.00600,pose=0.33455)   # recomputed below from the sequential baseline, unrounded
if __name__=="__main__":
    S=[session4(c,i) for c,i in SEL4]; q=[stat(v22(x,f)) for x,d,f,R in S]; LIMIT=dict(expr=float(np.mean([a["expr"] for a in q])),pose=float(np.mean([a["pose"] for a in q]))); print("limits",LIMIT); rows=[]
    for n,g in (("FaceRelay",[dict(G=G,step=s) for G in (1,2,3) for s in range(8)]),("FAP",fap_inspired.GRID),("PCA",pca_codec.GRID),("Trioux",trioux_inspired.GRID)):
        if n not in sys.argv[1:]: continue
        for k in g:
            o=[];con=[]
            for ip,(x,d,f,R) in enumerate(S):
                r=CODERS[n](x,d,f,R,**k); o.append(measure(r)); tr=trace(int(len(x)/f*1000)+300,.05,0,0,0,np.random.default_rng([4,ip])); ok=playable(r,tr[np.rint(sends(r)*1000).astype(int)],400); con.append(replay(r,ok)[1].mean())
            rows.append(dict(coder=n,setting=json.dumps(k),**{c:float(np.mean([z[c] for z in o])) for c in o[0]},concealed=float(np.mean(con))))
        print(n,len(g),flush=True)
        pd.DataFrame(rows).to_csv(ROOT/f"results/external_tuning_{n}.csv",index=False); rows=[]
    if sys.argv[1:]!=["choose"]: sys.exit()
    d=pd.concat([pd.read_csv(ROOT/f"results/external_tuning_{n}.csv") for n in CODERS]); d["ok"]=(d.expr<=LIMIT["expr"])&(d.pose<=LIMIT["pose"])&(d.wait<=3)&(d.concealed<=.10); d.to_csv(ROOT/"results/external_tuning.csv",index=False); best={}
    for n,z in d.groupby("coder",sort=False): w=z[z.ok].sort_values("net").iloc[0]; best[n]=json.loads(w.setting); print(n,w.setting,w[["net","payload","expr","pose","wait","concealed"]].to_dict())
    (ROOT/"results/external_settings.json").write_text(json.dumps(dict(limits=LIMIT,settings=best),indent=1))
