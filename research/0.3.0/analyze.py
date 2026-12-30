"""Identity-level statistics, LaTeX macros and tables. Every manuscript number about this work comes from here."""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT=Path(__import__("os").environ["FACERELAY_ROOT"]); RES=ROOT/"results"; P=Path(__file__).resolve().parents[2]/"paper/ICMOCE2027"; rng=np.random.default_rng(20270131); M={}; claims=[]
def put(n,v,f="{:.2f}",src=""): M[n]=f.format(v); claims.append(dict(macro=n,printed=M[n],value=float(v),source=src))
def ci(a): a=np.asarray(a,float); b=a[rng.integers(0,len(a),(10000,len(a)))].mean(1); return np.percentile(b,[2.5,97.5])
rd=pd.read_csv(RES/"rd.csv"); net=pd.read_csv(RES/"net.csv"); W={"grid":"A","ravdess":"B"}
g=rd.groupby(["corpus","m"]).mean(numeric_only=True); piv=lambda c,v:rd[rd.corpus==c].pivot(index="id",columns="m",values=v)
n5=net[net.cond=="loss5"].groupby(["corpus","id","m"]).mean(numeric_only=True).reset_index(); tests=[]; stat={}
for c,w in W.items():
    for lab,m in (("Old","V2.2"),("New","FR G3 s1"),("Red","FR+R"),("Low","FR G3 s4"),("One","FR G1 s1"),("Five","FR G5 s1"),("Intra","V2.2 intra 1"),("NoRef","FR noref s1"),("NoGeo","FR nogeo s1"),("NoFilt","V2.2 no filter"),("Raw","RAW float32")):
        r=g.loc[(c,m)]
        for k,q,f,s in (("Pay","payload_kbps","{:.2f}",1),("Pkt","packet_kbps","{:.2f}",1),("Tr","transport_kbps","{:.2f}",1),("Ex","expr_mae","{:.1f}",1000),("Po","pose_mae","{:.3f}",1),("Me","mesh","{:.2f}",1000)): put(lab+k+w,r[q]*s,f,f"results/rd.csv corpus={c} m={m} {q}")
    t=piv(c,"transport_kbps"); red=100*(1-t["FR G3 s1"]/t["V2.2"]); lo,hi=ci(red); put("Save"+w,red.mean(),"{:.1f}","rd.csv paired transport saving %"); put("SaveLo"+w,lo,"{:.1f}","bootstrap"); put("SaveHi"+w,hi,"{:.1f}","bootstrap")
    e=piv(c,"expr_mae"); put("Within"+w,(e["FR G3 s1"]<=e["V2.2"]).sum(),"{:.0f}","identities with expr MAE <= V2.2"); d=(e["FR G3 s1"]-e["V2.2"])*1000; put("ExD"+w,d.mean(),"{:.2f}","paired expr MAE diff x1000"); l,h=ci(d); put("ExDLo"+w,l,"{:.2f}","bootstrap"); put("ExDHi"+w,h,"{:.2f}","bootstrap")
    tests.append((f"rate {c}",wilcoxon(t["FR G3 s1"],t["V2.2"]).pvalue))
    q=n5[n5.corpus==c].pivot(index="id",columns="m",values="expr_mae"); dd=(q["V2.2"]-q["FR"])*1000; l,h=ci(dd); put("LossD"+w,dd.mean(),"{:.1f}","net.csv loss5 paired expr MAE reduction x1000"); put("LossDLo"+w,l,"{:.1f}","bootstrap"); put("LossDHi"+w,h,"{:.1f}","bootstrap"); tests.append((f"loss5 {c}",wilcoxon(q["FR"],q["V2.2"]).pvalue))
    # framing decomposition: V2.2 payload with an intra per 3-frame datagram, compact 5-byte header, two length bytes, IPv4+UDP (counted from real payload bytes, not a separate implementation)
    fps=25 if c=="grid" else 30000/1001; fr=g.loc[(c,"V2.2 intra 3"),"payload_kbps"]+(5+2+28)*8*fps/3/1000; put("Frame"+w,fr,"{:.2f}","rd.csv V2.2 intra 3 payload + 35 bytes per 3-frame datagram"); put("FrameShare"+w,100*(g.loc[(c,"V2.2"),"transport_kbps"]-fr)/(g.loc[(c,"V2.2"),"transport_kbps"]-g.loc[(c,"FR G3 s1"),"transport_kbps"]),"{:.0f}","share of saving from framing"); put("CodeGain"+w,100*(1-g.loc[(c,"FR G3 s1"),"transport_kbps"]/fr),"{:.0f}","saving beyond framing")
    put("GeoGain"+w,100*(1-g.loc[(c,"FR G3 s1"),"mesh"]/g.loc[(c,"FR nogeo s1"),"mesh"]),"{:.0f}","mesh error reduction by geometry weighting"); put("GeoCost"+w,100*(g.loc[(c,"FR G3 s1"),"expr_mae"]/g.loc[(c,"FR nogeo s1"),"expr_mae"]-1),"{:.0f}","expr MAE increase by geometry weighting"); put("RefGain"+w,100*(1-g.loc[(c,"FR G3 s1"),"payload_kbps"]/g.loc[(c,"FR noref s1"),"payload_kbps"]),"{:.0f}","payload saving from reference prediction")
    N=net[net.corpus==c].groupby(["cond","m"]).mean(numeric_only=True)
    for cond,cn in (("loss5","LF"),("loss1","LO"),("loss10","LT"),("loss20","LW"),("jitter50","J"),("compound_hard","H"),("burst10","B"),("compound_mid","C")):
        for m,mn in (("V2.2","Old"),("V2.2 +80ms","Late"),("V2.2 intra1","Intra"),("FR","New"),("FR+R","Red")):
            put(f"{mn}C{cn}{w}",100*N.loc[(cond,m),"concealed"],"{:.1f}",f"net.csv {cond} {m} concealed %"); put(f"{mn}E{cn}{w}",1000*N.loc[(cond,m),"expr_mae"],"{:.1f}",f"net.csv {cond} {m} expr MAE x1000"); put(f"{mn}O{cn}{w}",N.loc[(cond,m),"outage_ms"],"{:.0f}",f"net.csv {cond} {m} mean outage ms")
        cen=net[(net.corpus==c)&(net.cond==cond)].groupby("m").censored.mean()*100; put(f"OldZ{cn}{w}",cen["V2.2"],"{:.0f}","sessions ending inside an outage %"); put(f"NewZ{cn}{w}",cen["FR"],"{:.0f}","sessions ending inside an outage %")
o=sorted(tests,key=lambda x:x[1]); run=0; holm={}
for k,(n,p) in enumerate(o): run=max(run,min(1,p*(len(o)-k))); holm[n]=run
stat["wilcoxon"]={n:dict(p=p,holm=holm[n]) for n,p in tests}; put("PMax",max(holm.values()),"{:.1e}","largest Holm-adjusted p"); mant,ex=f"{max(holm.values()):.1e}".split("e"); M["PMax"]=f"{mant}\\times10^{{{int(ex)}}}"
F=[pd.read_csv(f) for f in sorted(glob.glob(str(RES/"recon_[gr]*.csv")))]
if F:
    r=pd.concat(F); assert not r.duplicated(["corpus","id","clip","m"]).any(), "duplicate reconstruction rows"; r.to_csv(RES/"recon_all.csv",index=False); 
    for k in ("al_face","al_mouth","al_eyes","nme_face","mouth_ap_mae"): r[k]=r[k]*100
    r["eye_corr"]=r[["eye_l_corr","eye_r_corr"]].mean(axis=1); ident=r.groupby(["corpus","m","id"]).mean(numeric_only=True); T=ident.groupby(["corpus","m"]).mean(); T.to_csv(RES/"recon_summary.csv"); stat["recon_n"]=ident.groupby(["corpus","m"]).size().unstack(0).to_dict()
    for c,w in W.items():
        if c not in T.index: continue
        for m,mn in (("Static portrait","St"),("V2.2","Ov"),("V2.2 codec, FR renderer","Om"),("FR","Fr"),("FR low","Fl"),("Uncoded, FR renderer","Un"),("V2.2 loss5","Ol"),("FR loss5","Fk"),("V2.1 renderer","Oo"),("Source crop re-detected","Sr")):
            for k,kn,f in (("al_face","Af","{:.2f}"),("al_mouth","Am","{:.2f}"),("nme_face","Nf","{:.1f}"),("mouth_ap_mae","Ma","{:.2f}"),("mouth_ap_corr","Mc","{:.2f}"),("eye_corr","Ec","{:.2f}"),("yaw_corr","Yc","{:.2f}")):
                if k in T.columns and np.isfinite(T.loc[(c,m),k]): put(mn+kn+w,T.loc[(c,m),k],f,f"recon_summary.csv {c} {m} {k}")
        for a,b,nm in (("FR","V2.2","PoseFix"),("FR","Static portrait","VsStatic"),("V2.2","Static portrait","OldVsStatic")):
            d=ident.loc[(c,b),"al_face"]-ident.loc[(c,a),"al_face"]; l,h=ci(d); put(nm+w,d.mean(),"{:.2f}",f"paired al_face {b} - {a}"); put(nm+"Lo"+w,l,"{:.2f}","bootstrap"); put(nm+"Hi"+w,h,"{:.2f}","bootstrap"); put(nm+"N"+w,(d>0).sum(),"{:.0f}","identities improved")
        b=r[(r.corpus==c)&(r.m=="FR")][["blink_src","blink_out","blink_match"]].sum(); put("BlinkHit"+w,b.blink_match,"{:.0f}","matched blinks"); put("BlinkSrc"+w,b.blink_src,"{:.0f}","blinks"); put("BlinkF"+w,2*b.blink_match/(b.blink_src+b.blink_out) if b.blink_src+b.blink_out else 0,"{:.2f}","pooled blink F1, threshold 0.4, 150 ms")
    for m in T.loc["grid"].index:
        if "crf" in m:
            k=m.replace(".","").replace(" crf","").replace("H264","Avc").replace("HEVC","Hevc").replace("AV1","Avi"); k="".join(ch if ch.isalpha() else "ABCDEFGHIJ"[int(ch)] for ch in k)
            for q,qn,f in (("kbps","Kb","{:.1f}"),("transport_kbps","Tk","{:.1f}"),("al_face","Af","{:.2f}"),("al_mouth","Am","{:.2f}"),("nme_face","Nf","{:.1f}"),("mouth_ap_corr","Mc","{:.2f}"),("mouth_ap_mae","Ma","{:.2f}"),("eye_corr","Ec","{:.2f}"),("coverage","Cv","{:.2f}")): put(k+qn,T.loc[("grid",m),q],f,f"recon_summary.csv grid {m} {q}")
    prof=[json.loads(Path(f).read_text()) for f in glob.glob(str(ROOT/"work/profiles/log_*.json"))]; jb=[x["jpeg_bytes"] for q in prof for x in q if x["id"] in set(r[r.corpus=="grid"].id)]; put("RefBytes",np.mean(jb)/1000,"{:.1f}","JPEG reference kB"); 
    for s,n in ((10,"Ten"),(60,"Sixty"),(600,"SixH")): put("Amort"+n,np.mean(jb)*8/s/1000,"{:.2f}","reference amortized kbps")
tf=glob.glob(str(RES/"time_*.json"))
if tf:
    t=pd.concat([pd.DataFrame(json.loads(Path(f).read_text())) for f in tf]); S=t.groupby(["size","cores"]).mean(numeric_only=True); S.to_csv(RES/"time_summary.csv")
    for (s,c),v in S.iterrows():
        k={128:"S",256:"M",384:"L",512:"X"}[s]+("a" if c==1 else "b")
        for q,qn,f in (("fps","Fps","{:.1f}"),("video_decode_mean","Vd","{:.1f}"),("perception_mean","Pe","{:.1f}"),("encode_mean","En","{:.2f}"),("decode_mean","De","{:.2f}"),("render_mean","Re","{:.1f}"),("render_p95","Rp","{:.1f}"),("perception_p95","Pp","{:.1f}"),("video_encode_mean","Ve","{:.1f}"),("rss_mib","Rs","{:.0f}"),("prep_ms","Pr","{:.0f}"),("init_ms","In","{:.0f}")): put("T"+k+qn,v[q],f,f"time_summary.csv size={s} cores={c} {q}")
    v=S.loc[(256,1)]; put("SendMs",v.video_decode_mean+v.perception_mean+v.encode_mean,"{:.0f}","time_summary 256/1 core: decode+landmarks+encode"); put("RecvMs",v.decode_mean+v.render_mean,"{:.0f}","time_summary 256/1 core: decode+render"); q=t[(t["size"]==256)&(t.cores==1)].fps; put("FpsLo",q.min(),"{:.0f}","slowest of 9 runs"); put("FpsHi",q.max(),"{:.0f}","fastest of 9 runs"); put("CodecShare",100*(v.encode_mean+v.decode_mean)/(v.video_decode_mean+v.perception_mean+v.encode_mean+v.decode_mean+v.render_mean),"{:.1f}","codec share of pipeline time %")
if (RES/"codec_time.json").exists():
    for k,v in json.loads((RES/"codec_time.json").read_text())["ms_per_frame"].items(): put("Ct"+k.replace("22","").replace("_","").capitalize(),v,"{:.2f}","codec_time.json")
if (RES/"udp.json").exists():
    u=json.loads((RES/"udp.json").read_text())
    for m,k in (("V2.2","Old"),("FR","New"),("FR+R","Red")): put("Udp"+k,u[m]["ip_kbps"],"{:.2f}","udp.json captured IP bytes"); put("UdpN"+k,u[m]["received"],"{:.0f}","udp.json")
if (RES/"stride.csv").exists():
    s=pd.read_csv(RES/"stride.csv").groupby("stride").mean(numeric_only=True)
    for k,n in ((1,"A"),(2,"B"),(3,"C")): 
        for q,qn,f,z in (("expr_mae","Ex","{:.1f}",1000),("transport_kbps","Tr","{:.2f}",1),("perception_ms_per_video_frame","Pe","{:.1f}",1),("jaw_corr","Jc","{:.3f}",1)): put("Sd"+n+qn,s.loc[k,q]*z,f,f"stride.csv stride={k} {q}")
for k in ("Sa","Ma","La","Xa","Mb"):
    if f"T{k}En" in M: M[f"Codec{k}"]=f"{float(M[f'T{k}En'])+float(M[f'T{k}De']):.1f}"
(P/"numbers.tex").write_text("% generated by research/analyze.py; do not edit\n"+"".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k,v in M.items())); pd.DataFrame(claims).to_csv(RES/"numbers.csv",index=False); (RES/"statistics.json").write_text(json.dumps(stat,indent=1,default=str)); 
if __name__=="__main__": print(json.dumps(stat["wilcoxon"],indent=0)); print({k:M[k] for k in M if k.startswith(("Save","Within","ExD","LossD","Frame","CodeGain","Geo","RefGain","PMax","OldZ","NewZ","PoseFix","VsSt","OldVs","Blink"))})
