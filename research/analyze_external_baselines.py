"""Tables, tests and figures of the external comparison, from the archived measurements only.
usage: analyze_external_baselines.py [folder with external_*.csv(.gz)] [output folder for figures] [LaTeX macro file]"""
import sys,json,os; from pathlib import Path; import numpy as np,pandas as pd; from scipy.stats import wilcoxon
REPO=Path(__file__).resolve().parents[1]; RES=Path(sys.argv[1]) if len(sys.argv)>1 else REPO/"results"; FIG=Path(sys.argv[2]) if len(sys.argv)>2 else REPO/"figures"; TEX=Path(sys.argv[3]) if len(sys.argv)>3 else REPO/"outputs/numbers/external_numbers.tex"; FIG.mkdir(exist_ok=True); TEX.parent.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(20270131)
def rd(k): d=pd.concat([pd.read_csv(f) for f in sorted(RES.glob(f"external_{k}_[0-9]*.csv*"))],ignore_index=True); return d
def ci(a): a=np.asarray(a,float); a=a[np.isfinite(a)]; b=a[rng.integers(0,len(a),(10000,len(a)))].mean(1); return a.mean(),*np.percentile(b,[2.5,97.5])
NAME={"FaceRelay":"FaceRelay-CPU","FAP":"FAP-inspired","PCA":"PCA","Trioux":"Trioux-inspired","FAP independent":"FAP-inspired, independent","PCA independent":"PCA, independent"}
c=rd("codec"); n=rd("network"); r=rd("render"); a=rd("av1"); S=json.loads((RES/"external_settings.json").read_text()); assert not c.duplicated(["id","coder","setting"]).any() and not r.duplicated(["id","clip","coder"]).any() and not a.duplicated(["id","clip","setting"]).any()
f=c[c.frozen]; M={}; put=lambda k,v,q="{:.2f}":M.__setitem__(k,q.format(v)); KEY={"FaceRelay":"Fr","FAP":"Fp","PCA":"Pc","Trioux":"Tr","FAP independent":"Fi","PCA independent":"Pi"}
put("EPeople",c.id.nunique(),"{:.0f}"); clips=r.groupby(["id","clip"]).ngroups; put("EClips",clips,"{:.0f}"); put("EAv",a.id.nunique(),"{:.0f}")
g=f.groupby("coder")[["payload","framed","net","packets","expr","pose","mesh","wait"]].mean()
# ---- matched error and matched rate, by person
def at(d,x,y,v):
    """log-log interpolation of y at x=v over a sweep; nan outside it"""
    d=d.sort_values(x); X,Y=np.log(d[x].values),np.log(d[y].values); return float(np.exp(np.interp(np.log(v),X,Y))) if X[0]<=np.log(v)<=X[-1] else np.nan
tests={}; rows=[]
for m in ("FAP","PCA","Trioux","FAP independent","PCA independent"):
    for key,y in (("expr","net"),("mesh","net"),("net","expr"),("net","mesh"),("expr","payload")):
        o=[];w=[]
        for i,d in c.groupby("id"): t=d[(d.coder=="FaceRelay")&d.frozen].iloc[0]; o.append(at(d[d.coder==m],key,y,t[key])); w.append(t[y])
        o,w=np.array(o),np.array(w); ok=np.isfinite(o)
        if not ok.any(): rows.append(dict(competitor=NAME[m],matched_on=key,compared=y,people=0,outside_sweep=len(o))); continue
        s=100*(w[ok]/o[ok]-1); e=ci(s); p=wilcoxon(w[ok],o[ok]).pvalue; rows.append(dict(competitor=NAME[m],matched_on=key,compared=y,people=int(ok.sum()),outside_sweep=int((~ok).sum()),facerelay=w[ok].mean(),competitor_value=o[ok].mean(),facerelay_relative_percent=e[0],lo=e[1],hi=e[2],people_facerelay_lower=int((s<0).sum()),p=p))
        if key=="expr" and y=="net":
            put("E"+KEY[m]+"Mr",o[ok].mean()); lo,hi=sorted(map(abs,e[1:])); put("E"+KEY[m]+"Md",abs(e[0]),"{:.1f}"); put("E"+KEY[m]+"Ml",lo,"{:.1f}"); put("E"+KEY[m]+"Mh",hi,"{:.1f}"); assert e[1]*e[2]>0; M["E"+KEY[m]+"Ms"]="more" if e[0]>0 else "less"; put("E"+KEY[m]+"Mn",(s<0).sum(),"{:.0f}")
            if "independent" not in m: tests[f"rate at equal expression error, FaceRelay against {NAME[m]}"]=p
        if key=="mesh" and y=="net": put("E"+KEY[m]+"Gd",e[0],"{:+.1f}"); put("E"+KEY[m]+"Gl",e[1],"{:+.1f}"); put("E"+KEY[m]+"Gh",e[2],"{:+.1f}")
mt=pd.DataFrame(rows)
# ---- rendered video
for d in (r,a):
    d["eye"]=d[["eye_l_corr","eye_r_corr"]].mean(axis=1)
Q=["nme_face","al_face","mouth_ap_corr","ssim","eye"]
def agg(d,k):
    p=d.groupby([k,"id"])[Q].mean().groupby(k).mean(); b=d.groupby(k)[["bs","bo","bm"]].sum(); p["blink_precision"]=b.bm/b.bo; p["blink_recall"]=b.bm/b.bs; p["blink_f1"]=2*b.bm/(b.bo+b.bs); p["closures"]=b.bs; return p
R=agg(r,"coder"); AV=agg(a,"setting"); AV[["size","every","crf","payload","net","net_key"]]=a.groupby("setting")[["size","every","crf","payload","net","net_key"]].mean(); lab=lambda s:f"{s[0]} 1/{s[1]} q{s[2]}"; rate,qual=lab(S["av1_rate"]),lab(S["av1_quality"])
sub=r[r.id.isin(a.id.unique())]; sub=sub[sub.groupby(["id","coder"]).clip.transform(lambda s:s.rank(method="dense"))<=2]; RS=agg(sub,"coder"); x=sub[sub.coder=="FaceRelay"].groupby("id")[Q].mean(); y=a[a.setting==rate].groupby("id")[Q].mean().loc[x.index]
for k,t,nm,sc in (("nme_face","unaligned face error, FaceRelay against rate-matched AV1","U",100),("mouth_ap_corr","mouth correlation, FaceRelay against rate-matched AV1","M",1)):
    z=(x[k]-y[k])*sc; tests[t]=wilcoxon(z).pvalue; e=ci(z); q="{:+.2f}"; put("EAvD"+nm,e[0],q); put("EAvD"+nm+"l",e[1],q); put("EAvD"+nm+"h",e[2],q); rows.append(dict(competitor="AV1 "+rate,matched_on="rate",compared=k,people=len(z),outside_sweep=0,facerelay=x[k].mean(),competitor_value=y[k].mean(),facerelay_relative_percent=np.nan,lo=e[1],hi=e[2],p=tests[t]))
o=sorted(tests.items(),key=lambda t:t[1]); run=0; H={}
for k,(t,p) in enumerate(o): run=max(run,min(1,p*(len(o)-k))); H[t]=dict(p=float(p),holm=float(run))
sci=lambda p:"{0}\\times10^{{{1}}}".format(*(lambda u:(u[0],int(u[1])))(f"{p:.1e}".split("e"))) if p<.001 else f"{p:.3f}"
for t,v in H.items(): M["EP"+("Fp" if "FAP" in t else "Pc" if "PCA" in t else "Tr" if "Trioux" in t else "Au" if "unaligned" in t else "Am")]=sci(v["holm"])
# ---- network
N=n.groupby(["cond","coder","budget"])[["concealed","recovery","recovery_max","expr","pose"]].mean()
for m in ("FaceRelay","FAP","PCA","Trioux"):
    for cn,ck in (("loss5","L"),("burst5","B"),("jitter100","J"),("reorder","R"),("mixed","X")): put(f"E{KEY[m]}{ck}",100*N.loc[(cn,m,140),"concealed"],"{:.1f}"); put(f"E{KEY[m]}{ck}t",N.loc[(cn,m,140),"recovery"],"{:.0f}")
# ---- timing, storage
t=pd.DataFrame(json.loads((RES/"external_timing.json").read_text())); T=t.groupby("coder").mean(numeric_only=True); size=lambda *p:sum(os.path.getsize(q) for q in p)/1e6; PK=REPO/"facerelay_cpu"; land=3.758596; basis=size(PK/"renderer/portrait/data/basis_v4.npz")
store={"FaceRelay":land+basis+size(PK/"block/data/rigid_v4.npz"),"FAP":land+basis+size(REPO/"research/baselines/fap_inspired.npz"),"PCA":land+basis+size(REPO/"research/baselines/pca_30.npz"),"Trioux":land+basis+size(REPO/"research/baselines/trioux_inspired.npz")}
out=[]
for m in ("FAP","PCA","Trioux","FaceRelay"):
    q=T.loc[m]; k=R.loc[m]; w=N.loc[("loss5",m,140)]; out.append(dict(method=NAME[m],status="project method" if m=="FaceRelay" else "literature-inspired",people=c.id.nunique(),payload_kbps=g.payload[m],network_kbps=g.net[m],expression_mae=g.expr[m],pose_mae_deg=g.pose[m],mesh_error=g.mesh[m],aligned_nme_pct=100*k.al_face,unaligned_nme_pct=100*k.nme_face,blink_precision=k.blink_precision,blink_recall=k.blink_recall,blink_f1=k.blink_f1,mouth_r=k.mouth_ap_corr,ssim=k.ssim,cpu_fps_one_core=q.both_fps,processing_ms=1e3/q.both_fps,landmark_p95_ms=q.landmarks_p95,render_p95_ms=q.render_p95,coding_wait_ms=g.wait[m]/29.97*1e3,peak_ram_mib=q.rss,concealed_pct_loss5=100*w.concealed,recovery_ms_loss5=w.recovery,stored_models_mb=store[m]))
for s,l in ((rate,"AV1, rate-matched"),(qual,"AV1, quality-matched")):
    k=AV.loc[s]; tm=T.loc["AV1"] if s==rate else None; out.append(dict(method=f"{l} ({s})",status="real codec",people=a.id.nunique(),payload_kbps=k.payload,network_kbps=k.net,aligned_nme_pct=100*k.al_face,unaligned_nme_pct=100*k.nme_face,blink_precision=k.blink_precision,blink_recall=k.blink_recall,blink_f1=k.blink_f1,mouth_r=k.mouth_ap_corr,ssim=k.ssim,cpu_fps_one_core=tm.both_fps if tm is not None else np.nan,processing_ms=1e3/tm.both_fps if tm is not None else np.nan,peak_ram_mib=tm.rss if tm is not None else np.nan))
LP=None
if (RES/"external_liveportrait.csv").exists():
    LP=pd.read_csv(RES/"external_liveportrait.csv"); LP["eye"]=LP[["eye_l_corr","eye_r_corr"]].mean(axis=1); W=agg(LP,"coder"); I=[json.loads(v) for v in LP["info"].dropna()]; k=W.loc["LivePortrait"]; av=lambda q:float(np.mean([i[q] for i in I])); T1=json.loads((RES/"external_liveportrait_onecore.json").read_text()) if (RES/"external_liveportrait_onecore.json").exists() else None
    out.append(dict(method="LivePortrait (6 people, 300 frames)",status="official network and weights, CPU",people=LP.id.nunique(),aligned_nme_pct=100*k.al_face,unaligned_nme_pct=100*k.nme_face,blink_precision=k.blink_precision,blink_recall=k.blink_recall,blink_f1=k.blink_f1,mouth_r=k.mouth_ap_corr,ssim=k.ssim,cpu_fps_one_core=T1["fps"] if T1 else np.nan,processing_ms=1e3/T1["fps"] if T1 else np.nan,peak_ram_mib=T1["rss"] if T1 else np.nan,stored_models_mb=I[0]["weights_mb"]))
    for m,kk in (("LivePortrait","Lp"),("FaceRelay","Ls")): put("E"+kk+"U",100*W.nme_face[m],"{:.1f}"); put("E"+kk+"A",100*W.al_face[m]); put("E"+kk+"M",W.mouth_ap_corr[m]); put("E"+kk+"S",W.ssim[m])
    put("ELpT",av("motion_ms")/1e3+av("render_ms")/1e3,"{:.1f}"); put("ELpR",av("rss")/1024,"{:.1f}"); put("ELpW",I[0]["weights_mb"],"{:.0f}")
    if T1: put("ELpF",1/T1["fps"],"{:.0f}")
D=pd.DataFrame(out); D.to_csv(RES/"external_baselines.csv",index=False); mt=pd.DataFrame(rows); mt.to_csv(RES/"external_matched.csv",index=False); AV.sort_values("net").to_csv(RES/"external_av1_summary.csv"); N.to_csv(RES/"external_network_summary.csv"); (RES/"external_statistics.json").write_text(json.dumps(H,indent=1))
for m in ("FaceRelay","FAP","PCA","Trioux","FAP independent","PCA independent"):
    K="E"+KEY[m]; put(K+"Net",g.net[m]); put(K+"Pay",g.payload[m]); put(K+"Ex",1e3*g.expr[m],"{:.1f}"); put(K+"Po",g.pose[m],"{:.3f}"); put(K+"Ge",1e3*g.mesh[m],"{:.1f}")
    if m in R.index: put(K+"U",100*R.nme_face[m],"{:.1f}"); put(K+"A",100*R.al_face[m]); put(K+"B",R.blink_f1[m]); put(K+"M",R.mouth_ap_corr[m]); put(K+"S",R.ssim[m]); put(K+"F",T.both_fps[m],"{:.0f}"); put(K+"Rs",T.rss[m],"{:.0f}"); put(K+"W",g.wait[m]/29.97*1e3,"{:.0f}")
for s,K in ((rate,"EAr"),(qual,"EAq")): k=AV.loc[s]; put(K+"Net",k.net); put(K+"U",100*k.nme_face,"{:.1f}"); put(K+"A",100*k.al_face); put(K+"B",k.blink_f1); put(K+"M",k.mouth_ap_corr); put(K+"S",k.ssim)
put("EArF",T.both_fps["AV1"],"{:.0f}"); put("EArRs",T.rss["AV1"],"{:.0f}"); put("EFsU",100*RS.nme_face["FaceRelay"],"{:.1f}"); put("EFsM",RS.mouth_ap_corr["FaceRelay"]); put("EFsS",RS.ssim["FaceRelay"]); put("EFsB",RS.blink_f1["FaceRelay"]); put("EClos",R.closures["FaceRelay"],"{:.0f}")
# ---- table rows, bold for the best of the four motion coders at printed precision
SP=[("payload_kbps","{:.2f}",0,1),("network_kbps","{:.2f}",0,1),("expression_mae","{:.1f}",0,1e3),("mesh_error","{:.1f}",0,1e3),("unaligned_nme_pct","{:.2f}",0,1),("aligned_nme_pct","{:.1f}",0,1),("blink_f1","{:.2f}",1,1),("mouth_r","{:.2f}",1,1),("ssim","{:.2f}",1,1),("coding_wait_ms","{:.0f}",0,1),("concealed_pct_loss5","{:.1f}",0,1),("recovery_ms_loss5","{:.0f}",0,1),("cpu_fps_one_core","{:.0f}",1,1),("peak_ram_mib","{:.0f}",0,1)]
order=[3,0,1,2]+list(range(4,len(out))); best={k:(max if up else min)(float(q.format(out[j][k]*m)) for j in range(4)) for k,q,up,m in SP}; TR=[]
for j in order:
    w=out[j]; nm={"AV1, r":"AV1, similar rate","AV1, q":"AV1, higher rate","LivePo":"LivePortrait"}.get(w["method"][:6],w["method"]); cells=[]
    for k,q,up,m in SP:
        v=w.get(k,np.nan); z="--" if pd.isna(v) else (f"{v:.2f}" if v<1 and k=="cpu_fps_one_core" else q.format(v*m)); cells.append(f"\\textbf{{{z}}}" if j<4 and k!="peak_ram_mib" and float(z)==best[k] else z)
    TR.append(nm+" & "+" & ".join(cells)+"\\\\")
M["ExtRows"]="\\midrule ".join(["".join(TR[:4]),"".join(TR[4:])]); TEX.write_text("% generated by research/analyze_external_baselines.py; do not edit\n"+"".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k,v in M.items()))
# ---- report
def md(d,q="{:.3g}"): return "| "+" | ".join(map(str,d.columns))+" |\n|"+"---|"*d.shape[1]+"\n"+"\n".join("| "+" | ".join(v if isinstance(v,str) else ("N/A" if pd.isna(v) else (f"{v:.0f}" if float(v).is_integer() else q.format(v))) for v in w)+" |" for w in d.itertuples(index=False))+"\n"
A1=["method","payload_kbps","network_kbps","expression_mae","pose_mae_deg","aligned_nme_pct","unaligned_nme_pct","blink_precision","blink_recall","blink_f1","mouth_r","ssim"]; A2=["method","cpu_fps_one_core","processing_ms","landmark_p95_ms","render_p95_ms","coding_wait_ms","peak_ram_mib","concealed_pct_loss5","recovery_ms_loss5","stored_models_mb"]
txt=f"""# Results: prospective comparison with external methods

Generated by `research/analyze_external_baselines.py` from the tables in `results/`. Protocol: `research/protocols/PROTOCOL_EXTERNAL_BASELINES.md`, committed before the data was downloaded. {c.id.nunique()} new CREMA-D actors, {clips} rendered clips, AV1 on {a.id.nunique()} of them.

FAP-inspired, PCA and Trioux-inspired are coders written here after the literature. They are not reproductions of the original systems. N/A means that the quantity does not exist for the method or was not measured for that setting.

## Accuracy and rate at the settings fixed on development data

{md(D[A1])}
## Cost and loss behaviour

One core, 256 x 256 output, 600 frames, three people, three repeats. Processing covers reading, landmarks, coding, rendering and writing. For AV1 it is encoding plus decoding. Concealment: 5% independent loss, 140 ms total delay.

{md(D[A2])}
## Matched comparisons, by person

Negative percentages favour FaceRelay-CPU. The last two rows are differences against AV1 at a similar rate.

{md(mt)}
## Primary tests

{md(pd.DataFrame([dict(test=k,p=f"{v['p']:.2g}",holm=f"{v['holm']:.2g}") for k,v in H.items()]))}
## Loss, jitter and reordering

{md((100*n.groupby(["cond","coder","budget"]).concealed.mean()).unstack().reset_index().rename(columns=lambda q:f"{q} ms" if isinstance(q,int) else q))}
Concealed frames in percent. Recovery times are in `results/external_network_summary.csv`.

## AV1, all settings

{md(AV.sort_values("net").reset_index()[["setting","payload","net","net_key","nme_face","al_face","mouth_ap_corr","blink_f1","ssim"]])}
"""
(REPO/"EXTERNAL_BASELINE_RESULTS.md").write_text(txt)
# ---- figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt,matplotlib.ticker; plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"pdf.fonttype":42,"savefig.bbox":"tight"})
STY={"FaceRelay":("#0B5394","o","-"),"FAP":("#B45309","s","--"),"PCA":("#2E8B74","^","-."),"Trioux":("#7A4FA3","*",":"),"FAP independent":("#B45309","s",":"),"PCA independent":("#2E8B74","^",":")}
fig,ax=plt.subplots(2,1,figsize=(3.45,3.5),layout="constrained",sharex=True); G=c.groupby(["coder","setting"])[["net","expr","mesh"]].mean()
for z,k,l,top in ((ax[0],"expr","Expr. MAE (×10⁻³)",16),(ax[1],"mesh","Mesh error (×10⁻³)",6.4)):
    for m,(col,mk,ls) in STY.items(): d=G.loc[m].sort_values("net"); hollow="independent" in m; z.plot(d.net,1e3*d[k],ls,marker=mk,ms=6 if mk=="*" else 3.6,color=col,lw=1.1,mfc="white" if hollow else col,label=NAME[m])
    for m in ("FaceRelay","FAP","PCA","Trioux"): z.plot(g.net[m],1e3*g[k][m],"o",ms=9,mfc="none",mec="black",mew=.9,label="Setting fixed in advance" if m=="Trioux" else None,ls="none")
    z.set_ylabel(l); z.set_ylim(0,top); z.set_xlim(2.9,6.8); z.grid(alpha=.25,lw=.5)
ax[1].set_xlabel("Rate with IPv4 and UDP headers (kbps)"); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncols=2,fontsize=7,columnspacing=.8,handlelength=2.4); fig.savefig(FIG/"external_rate_distortion.pdf"); plt.close(fig)
B=[("AV1, encode and decode",T.both_fps["AV1"],T.rss["AV1"])]+[(NAME[m],T.both_fps[m],T.rss[m]) for m in ("Trioux","PCA","FAP","FaceRelay")]
if LP is not None and T1: B=[("LivePortrait",T1["fps"],T1["rss"])]+B
fig,ax=plt.subplots(1,2,figsize=(5.4,2.1),layout="constrained",sharey=True)
for z,j,l in ((ax[0],1,"Frames per second, one core"),(ax[1],2,"Peak memory (MiB)")):
    v=[b[j] for b in B]; z.plot(v,range(len(B)),"o",color="#0B5394",ms=6); z.set_xscale("log"); z.set_xlabel(l); z.set_xticks([.1,1,10,100,1000] if j==1 else [200,500,1500]); z.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda q,_:f"{q:g}")); z.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); z.set_yticks(range(len(B)),[b[0] for b in B]); z.grid(axis="x",alpha=.3,lw=.5); z.margins(x=.22,y=.12)
    for q,w in enumerate(v): z.annotate(f"{w:.2g}" if w<1 else f"{w:.0f}",(w,q),xytext=(6,4),textcoords="offset points",fontsize=7)
ax[0].axvline(30,color="#777",lw=.8,ls=":"); fig.savefig(FIG/"external_cpu_complexity.pdf"); plt.close(fig)
print(D.round(3).T.to_string()); print(mt.round(3).to_string()); print(json.dumps(H,indent=1))
