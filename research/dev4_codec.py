from cod4 import *
rows=[]
for c,i in SEL4:
    x,det,fps,R=session4(c,i); add=lambda m,r:rows.append(dict(c=c,id=i,m=m,**stat(r))); add("V2.2",v22(x,fps)); add("V2.2 nofilter",v22(x,fps,smoothing="none"))
    for G in (1,2,3,5):
        for s in range(5): add(f"klt_dct_a0.5 G{G} s{s}",code(x,det,fps,R,"klt_dct_a0.5",G,s))
    for m in ("klt_dct_a0","klt_dct_a0.25","klt_dct_a0.75","scalar_diff_a0","scalar_diff_a0.5","dct_only_a0","dct_only_a0.5","klt_only_a0.5","klt_diff_a0.5"):
        for s in range(6): add(f"{m} G3 s{s}",code(x,det,fps,R,m,3,s))
d=pd.DataFrame(rows); d.to_csv(ROOT/"results/dev4_codec.csv",index=False); g=d.groupby("m",sort=False)[["expr","pose","shift","scale","pay","net"]].mean(); L=g.loc["V2.2"]; g["ok"]=(g.expr<=L.expr)&(g.pose<=L.pose); print(g.round(5).to_string()); q=g[g.ok&g.index.str.startswith("klt_dct_a0.5")&~g.index.str.contains("G5")]; print("RULE ->",q.net.idxmin(),q.net.min(),"V2.2 limits",L.expr,L.pose)
