"""0.4.0 statistics and paper numbers. Unit: the person. Every manuscript result is written here as a LaTeX macro."""
import json,re,sys; from pathlib import Path; import numpy as np,pandas as pd; from scipy.stats import wilcoxon
ROOT=Path(__import__("os").environ["FACERELAY_ROOT"]); RES=ROOT/"results"; P=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"outputs/numbers"; rng=np.random.default_rng(20270131); M={};src=[]
def put(n,v,f="{:.2f}",s=""):
    assert n.isalpha() and np.isfinite(v),(n,v); assert n not in M,n; M[n]=f.format(v); src.append(dict(macro=n,printed=M[n],value=float(v),source=s))
def ci(a): a=np.asarray(a,float); return np.percentile(a[rng.integers(0,len(a),(10000,len(a)))].mean(1),[2.5,97.5])
def three(n,a,f,s): l,h=ci(a); put(n,np.mean(a),f,s); put(n+"Lo",l,f,s+" bootstrap"); put(n+"Hi",h,f,s+" bootstrap")
def read(k): 
    d=pd.concat([pd.read_csv(f) for f in sorted(RES.glob(f"{k}_[0-9]*.csv*"))],ignore_index=True); return d
c=read("test4_codec"); c["k"]=c.m+" s"+c.s.astype(str); assert not c.duplicated(["id","k"]).any(); N=c.id.nunique(); put("NP",N,"{:.0f}","people"); g=c.groupby("k").mean(numeric_only=True); piv=lambda q:c.pivot(index="id",columns="k",values=q)
A="klt_dct_a0.5 s2"
for n,k in (("Old","V2.2 s0"),("Nof","V2.2 no filter s0"),("Ref","V2.2 refresh s0"),("Three","0.3.0 s1"),("New",A),("One","klt_dct_a0.5 G1 s2"),("Five","klt_dct_a0.5 G5 s2"),("Red","redundant s2"),("Sca","scalar_diff_a0 s2"),("Dct","dct_only_a0 s2"),("Unw","klt_dct_a0 s2"),("Norig","no shift or scale s2"),("Half","reduced K31 b5 f2 s0"),("Hsx","reduced K31 b6 f2 s0")):
    for q,qn,f,z in (("pay","Pay","{:.2f}",1),("net","Net","{:.2f}",1),("expr","Ex","{:.1f}",1000),("pose","Po","{:.3f}",1),("geom","Ge","{:.1f}",1)): put(n+qn,g.loc[k,q]*z,f,f"test4_codec {k} {q}")
def matched(comp,q):
    """network rate of comp at the proposed code's error, person by person, log-log interpolation over the step sweep"""
    o=[]
    for i,d in c.groupby("id"):
        d=d.set_index("k"); s=d[d.m==comp].sort_values(q); t=d.loc[A,q]; assert s[q].min()<=t<=s[q].max(),(i,comp,q); o.append(np.exp(np.interp(np.log(t),np.log(s[q]),np.log(s.net))))
    return np.array(o)
new=c[c.k==A].sort_values("id").net.values; tests={}
for comp,n in (("scalar_diff_a0","Sc"),("dct_only_a0","Dc"),("klt_dct_a0","Uw"),("scalar_diff_a0.5","Sw"),("klt_only_a0.5","Ko")):
    for q,qn in (("expr","E"),("geom","G")):
        r=matched(comp,q); put(f"M{n}{qn}",r.mean(),"{:.2f}",f"net rate of {comp} at matched {q}"); three(f"S{n}{qn}",100*(1-new/r),"{:.1f}",f"saving over {comp} at matched {q}, %")
        if comp=="scalar_diff_a0" and q=="expr": tests["rate against scalar comparator, equal expression error"]=wilcoxon(new,r).pvalue
v=piv("net"); three("SOld",100*(1-v[A]/v["V2.2 s0"]),"{:.1f}","saving over V2.2, %")
e=piv("expr"); put("WithinOld",(e[A]<=e["V2.2 s0"]).sum(),"{:.0f}","people at or below V2.2 expression error")
# exact accounting of the V2.2 to proposed difference: framing and grouping is the implemented scalar comparator
put("ShareFrame",100*(g.loc["V2.2 s0","net"]-matched("scalar_diff_a0","expr").mean())/(g.loc["V2.2 s0","net"]-new.mean()),"{:.0f}","share of the saving over V2.2 already reached by the scalar comparator at equal expression error")
r=read("test4_recon"); assert not r.duplicated(["id","clip","m"]).any(); put("NClip",r.groupby(["id","clip"]).ngroups,"{:.0f}","rendered clips"); r["eye_corr"]=r[["eye_l_corr","eye_r_corr"]].mean(axis=1)
R=r.groupby(["m","id"]).mean(numeric_only=True); S=r.groupby(["m","id"])[["bs","bo","bm"]].sum(); T=R.groupby("m").mean(); B=S.groupby("m").sum()
def f1(m): z=S.loc[m]; z=z[z.bs>0]; return 2*z.bm/(z.bs+z.bo)
for n,m in (("St","still"),("Ov","V2.2"),("Th","0.3.0"),("Nr","no rigid"),("Nw",A),("Un","uncoded"),("Cs","klt_dct_a0.5 s6"),("Cu","klt_dct_a0 s6"),("Cd","scalar_diff_a0 s6"),("Sr","source redetected")):
    for q,qn,f,z in (("nme_face","U","{:.1f}",100),("al_face","A","{:.2f}",100),("al_mouth","Mo","{:.2f}",100),("mouth_ap_corr","Mc","{:.2f}",1),("open_ratio","Or","{:.2f}",1),("eye_corr","Ec","{:.2f}",1),("ssim","Ss","{:.2f}",1)):
        if np.isfinite(T.loc[m,q]): put("R"+n+qn,T.loc[m,q]*z,f,f"test4_recon {m} {q}")
    b=B.loc[m]; put("R"+n+"Fp",2*b.bm/(b.bs+b.bo) if b.bs+b.bo else 0,"{:.2f}",f"test4_recon {m} pooled blink F1"); 
    if m in ("0.3.0",A): put("R"+n+"Bm",b.bm,"{:.0f}","matched closures"); put("R"+n+"Bo",b.bo,"{:.0f}","output closures"); put("R"+n+"Pf",f1(m).mean(),"{:.2f}","mean per-person blink F1")
put("BlinkS",B.loc[A].bs,"{:.0f}","source closures, both eyes"); put("BlinkP",len(f1(A)),"{:.0f}","people with a closure")
d=(R.loc["0.3.0","nme_face"]-R.loc[A,"nme_face"])*100; three("DU",d,"{:.1f}","unaligned face error, 0.3.0 minus 0.4.0, points")
put("DUcount",(d>0).sum(),"{:.0f}","people with lower unaligned error"); tests["unaligned face error"]=wilcoxon(R.loc["0.3.0","nme_face"],R.loc[A,"nme_face"]).pvalue
d=f1(A)-f1("0.3.0").reindex(f1(A).index); three("DB",d,"{:.2f}","blink F1 difference per person"); tests["blink F1"]=wilcoxon(f1(A),f1("0.3.0").reindex(f1(A).index)).pvalue
d=(R.loc["0.3.0","al_face"]-R.loc[A,"al_face"])*100; three("DA",d,"{:.2f}","aligned face error, 0.3.0 minus 0.4.0, points")
o=sorted(tests.items(),key=lambda x:x[1]); run=0;H={}
for k,(n,p) in enumerate(o): run=max(run,min(1,p*(len(o)-k))); H[n]=dict(p=p,holm=run)
def sci(p): a,b=f"{p:.1e}".split("e"); return f"{a}\\times10^{{{int(b)}}}"
for n,k in zip(("PRate","PUnal","PBlink"),("rate against scalar comparator, equal expression error","unaligned face error","blink F1")): M[n]=sci(H[k]["holm"]); src.append(dict(macro=n,printed=M[n],value=H[k]["holm"],source="Wilcoxon, Holm over three"))
n=read("test4_net"); G=n.groupby(["cond","m","budget"]).mean(numeric_only=True); Gp=n.groupby(["cond","m","budget","id"]).mean(numeric_only=True)
for cn,cc in (("Lf","loss5"),("Bt","burst10"),("Jh","jitter100"),("Mx","mixed")):
    for mn,m in (("Old","V2.2"),("Ref","V2.2 refresh"),("Sca","scalar"),("New","proposed"),("One","proposed G1"),("Red","redundant"),("Ro","redundant G1")):
        for bn,b in (("a",100),("b",140),("c",200),("d",260)):
            if (cc,m,b) in G.index: put(f"N{cn}{mn}{bn}",100*G.loc[(cc,m,b),"concealed"],"{:.1f}",f"test4_net {cc} {m} budget {b} concealed %"); put(f"O{cn}{mn}{bn}",G.loc[(cc,m,b),"outage"],"{:.0f}",f"test4_net {cc} {m} budget {b} mean outage ms"); put(f"X{cn}{mn}{bn}",1000*G.loc[(cc,m,b),"expr"],"{:.1f}",f"test4_net {cc} {m} budget {b} expr")
if any(RES.glob("test4_av1_[0-9]*.csv*")) and "noav1" not in sys.argv:
    a=read("test4_av1"); assert not a.duplicated(["id","clip","m"]).any(); a["eye_corr"]=a[["eye_l_corr","eye_r_corr"]].mean(axis=1); put("NAv",a.id.nunique(),"{:.0f}","people coded with AV1"); q=a.groupby(["m","id"]).mean(numeric_only=True).groupby("m").mean(); z=a.groupby("m")[["bs","bo","bm"]].sum(); q["blink"]=2*z.bm/(z.bs+z.bo); q.to_csv(RES/"av1_summary4.csv"); ids=a.id.unique(); sub=r[r.id.isin(ids)]; k=sub.groupby(["id","m"]).clip.transform(lambda s:s.rank(method="dense")); sub=sub[k<=2]; t=sub[sub.m==A].groupby("id").mean(numeric_only=True).mean(); zb=sub[sub.m==A][["bs","bo","bm"]].sum(); av_new=dict(U=t.nme_face*100,A=t.al_face*100,Mc=t.mouth_ap_corr,Ss=t.ssim,B=2*zb.bm/(zb.bs+zb.bo),net=c[(c.k==A)&c.id.isin(ids)].net.mean()); json.dump(av_new,open(RES/"av1_reference4.json","w"))
    for k_,v_ in av_new.items(): put("AvN"+k_.replace("net","Net"),v_,"{:.2f}" if k_ not in("U",) else "{:.1f}","proposed on the AV1 subset")
    ok=q[(q.nme_face*100<=av_new["U"])]; best=ok.net_nokey.idxmin(); lo=q.net_nokey.idxmin()
    # cheapest AV1 setting that matches the avatar on unaligned face error AND mouth correlation
    both=q[(q.nme_face*100<=av_new["U"])&(q.mouth_ap_corr>=av_new["Mc"])]; bb=both.net_nokey.idxmin()
    for n_,m_ in (("Ab",best),("Ac",bb),("Al",lo)):
        s_=re.match(r"AV1 (\d+) 1/(\d) q(\d+)",m_).groups(); M[n_+"Set"]=f"${s_[0]}^2$, "+{"1":"full","2":"half","4":"quarter"}[s_[1]]+f" frame rate, CRF {s_[2]}"; src.append(dict(macro=n_+"Set",printed=M[n_+"Set"],value=np.nan,source="av1_summary4 "+m_))
        for qq,qn,f,zz in (("media_nokey","Med","{:.1f}",1),("net_nokey","Net","{:.1f}",1),("net","Key","{:.1f}",1),("nme_face","U","{:.1f}",100),("al_face","A","{:.2f}",100),("mouth_ap_corr","Mc","{:.2f}",1),("ssim","Ss","{:.2f}",1),("blink","B","{:.2f}",1)): put(n_+qn,q.loc[m_,qq]*zz,f,f"av1_summary4 {m_} {qq}")
L=json.loads((ROOT/f"work/ref_crema.json").read_text()); put("RefK",np.mean([x["jpeg_bytes"] for x in L])/1000,"{:.1f}","portrait JPEG kB"); put("RefT",np.mean([x["jpeg_bytes"] for x in L])*8/60/1000,"{:.2f}","portrait over 60 s, kbps")
if (RES/"live4.json").exists():
    l=json.loads((RES/"live4.json").read_text())
    for mg,n_ in ((40,"La"),(60,"Lb")):
        s_=[x for x in l if round(x["margin_ms"])==mg]; F=sum(x["frames"] for x in s_); put(n_+"Med",np.mean([x["capture_to_render_ms"][0] for x in s_]),"{:.0f}","live4 median capture to render"); put(n_+"Pn",np.mean([x["capture_to_render_ms"][2] for x in s_]),"{:.0f}","live4 P99"); put(n_+"Miss",100*sum(x["render_deadline_misses"] for x in s_)/F,"{:.2f}","live4 % late renders"); put(n_+"Con",100*sum(x["concealed_frames"] for x in s_)/F,"{:.2f}","live4 % concealed"); put(n_+"Sp",np.mean([x["sender_ms"][2] for x in s_]),"{:.0f}","live4 sender P99 ms")
    put("LiveF",sum(x["frames"] for x in l),"{:.0f}","live frames"); put("LiveN",len(l),"{:.0f}","live runs")
if (RES/"time4.json").exists():
    t=pd.DataFrame(json.loads((RES/"time4.json").read_text())); t["codec"]=t.encode+t.decode; Q=t.groupby("size").mean(numeric_only=True)
    for s_,n_ in ((128,"Ts"),(256,"Tm"),(384,"Tl"),(512,"Tx")):
        for qq,qn,f in (("perception","Pe","{:.1f}"),("encode","En","{:.2f}"),("decode","De","{:.2f}"),("codec","Co","{:.2f}"),("render","Re","{:.1f}"),("render_p95","Rp","{:.1f}"),("sender_fps","Sf","{:.0f}"),("receiver_fps","Rf","{:.0f}"),("both_fps","Bf","{:.1f}"),("rss","Rs","{:.0f}")): put(n_+qn,Q.loc[s_,qq],f,f"time4 size {s_} {qq}")
    b_=t[t["size"]==256].both_fps; put("TmLo",b_.min(),"{:.1f}","slowest run"); put("TmHi",b_.max(),"{:.1f}","fastest run")
P.mkdir(parents=True,exist_ok=True); (P/"numbers.tex").write_text("% generated by research/analyze4.py; do not edit\n"+"".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k,v in M.items())); pd.DataFrame(src).to_csv(RES/"numbers4.csv",index=False); (RES/"statistics4.json").write_text(json.dumps(H,indent=1)); T.to_csv(RES/"recon_summary4.csv")
if __name__=="__main__": print(json.dumps(H)); print({k:v for k,v in M.items() if not k.startswith(("N","O","X"))})
