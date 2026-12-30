"""Prospective comparison with external methods. Stages, in order:
  prepare            landmarks and portraits of the 43 new people
  codec A B          rates and motion errors, all sweeps         network A B   shared channel, 20 trials
  render A B         rendered and re-detected video              av1 A B       every second person
  export-lp | score-lp   frames for LivePortrait, and its scores  timing        one core, idle machine
A B is a range of people. Settings come from results/external_settings.json and are never changed here."""
import sys; STAGE=sys.argv[1]; A,B=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>3 else (0,43); sys.argv=[sys.argv[0],"0","0"]
from pathlib import Path; sys.path[:0]=[str(Path(__file__).resolve().parent/"baselines")]
from shared import *; import subprocess,os
RES=ROOT/"results"; SET=json.loads((RES/"external_settings.json").read_text())["settings"] if (RES/"external_settings.json").exists() else {}
def PEOPLE():
    P=[("crema2",m["id"]) for m in json.loads((ROOT/"data/manifest_crema2.json").read_text())]; r={x["id"] for x in json.loads((ROOT/"work/ref_crema2.json").read_text())}; return [p for p in P if p[1] in r]
SWEEP={"FaceRelay":[dict(SET.get("FaceRelay",{}),step=s) for s in range(7)],"FAP":[dict(SET.get("FAP",{}),step=s) for s in range(7)],"PCA":[dict(SET.get("PCA",{}),step=s) for s in range(7)],"Trioux":[dict(SET.get("Trioux",{}),b=b) for b in (3,4,5,6,7,8)]}
for _n in ("FAP","PCA"): SWEEP[_n+" independent"]=[dict(k,I=1) for k in SWEEP[_n]]; CODERS[_n+" independent"]=CODERS[_n]; SET[_n+" independent"]=dict(SET.get(_n,{}),I=1)
if STAGE=="prepare":
    ids=[m["id"] for m in json.loads((ROOT/"data/manifest_crema2.json").read_text())]; H=Path(__file__).resolve().parent
    subprocess.run([sys.executable,str(H/"extract.py"),"crema2",",".join(ids[A:B]),"0","1","1"],check=True,stderr=subprocess.DEVNULL)
    if B>=43:
        import time
        while sum(1 for _ in (ROOT/"feat/crema2").glob("*/*.npz"))<len(ids)*11: time.sleep(5)
        subprocess.run([sys.executable,str(H/"refs.py"),"crema2",",".join(ids)],check=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL); L=json.loads((ROOT/f"work/profiles/log_crema2_{ids[-1]}.json").read_text()); (ROOT/"work/ref_crema2.json").write_text(json.dumps([dict(corpus="crema2",**r) for r in L if r["frame"] is not None],indent=1)); print("portrait rejected",[r["id"] for r in L if r["frame"] is None],"fallback",[(r["id"],r["frame"]) for r in L if r["frame"]])
if STAGE=="codec":
    rows=[]
    for c,i in PEOPLE()[A:B]:
        x,det,fps,R=session4(c,i); off=geometry(person(c,i)["L0"]); v0=verts(x,R,off)
        for n,S in SWEEP.items():
            for k in S: r=CODERS[n](x,det,fps,R,**k); rows.append(dict(id=i,coder=n,setting=json.dumps(k,sort_keys=True),frozen=k==SET[n],undetected=int((~det).sum()),frames=len(x),**measure(r,R,off,v0)))
    pd.DataFrame(rows).to_csv(RES/f"external_codec_{A}.csv",index=False); print("codec",len(rows))
if STAGE=="network":
    rows=[]
    for ip,(c,i) in enumerate(PEOPLE()[A:B],A):
        x,det,fps,R=session4(c,i); C={n:CODERS[n](x,det,fps,R,**SET[n]) for n in CODERS}
        for ic,(cn,v) in enumerate(COND.items()):
            for s in range(1 if cn=="clean" else 20):
                tr=trace(int(len(x)/fps*1000)+300,*v,np.random.default_rng([20270131,ic,ip,s]))
                for n,r in C.items():
                    d=tr[np.rint(sends(r)*1000).astype(int)]
                    for L in BUDGETS:
                        ok=playable(r,d,L)
                        if ok is None: continue
                        y,bad=replay(r,ok); e=np.abs(y-x); O=runs(bad,fps); rows.append((i,cn,s,n,L,e[:,:31].mean(),e[:,31:34].mean(),bad.mean(),O.mean() if len(O) else 0,O.max() if len(O) else 0,bool(bad[-1])))
    pd.DataFrame(rows,columns="id cond seed coder budget expr pose concealed recovery recovery_max open_end".split()).to_csv(RES/f"external_network_{A}.csv",index=False); print("network",len(rows))
if STAGE in ("render","av1","export-lp","score-lp"):
    from test4_recon import source,facessim,evaluate,profile,LearnedRenderer; import cv2; cv2.setNumThreads(1)
if STAGE=="render":
    rows=[]
    for c,i in PEOPLE()[A:B]:
        p=person(c,i); prof=profile(c,i); x,det,fps,R=session4(c,i); off=np.cumsum([0]+[len(q["x"]) for q in p["clips"]]); rn=LearnedRenderer(prof,R); Y={n:CODERS[n](x,det,fps,R,**SET[n])["y"] for n in CODERS if "independent" not in n}; Y["uncoded"]=x   # refresh does not change a loss-free reconstruction
        for k,q in enumerate(p["clips"][:3]):
            S=source(c,i,q["clip"],prof)
            for n,y in Y.items(): F=np.array([rn.render(s) for s in y[off[k]:off[k+1]]]); rows.append(dict(id=i,clip=q["clip"],coder=n,**evaluate(q["x"],q["L"],prof,F,fps),ssim=facessim(S,F,q["L"],prof)))
        pd.DataFrame(rows).to_csv(RES/f"external_render_{A}.csv",index=False)
    print("render",len(rows))
if STAGE=="av1":
    from av1_codec import *; rows=[]
    for c,i in PEOPLE()[::2][A:B]:
        p=person(c,i); prof=profile(c,i); fps=p["clips"][0]["fps"]; S=[source(c,i,q["clip"],prof) for q in p["clips"]]; off=np.cumsum([0]+[len(s) for s in S]); F=np.concatenate(S)
        for size,f,crf in SETTINGS:
            z,D,_,_=encode(F[::f],size,fps/f,crf); r=rates(z,f,len(F)/fps)
            for k in (0,1): q=p["clips"][k]; O=restore(D,range(off[k],off[k+1]),f,size); rows.append(dict(id=i,clip=q["clip"],setting=f"{size} 1/{f} q{crf}",size=size,every=f,crf=crf,**r,**evaluate(q["x"],q["L"],prof,O,fps),ssim=facessim(S[k],O,q["L"],prof)))
        pd.DataFrame(rows).to_csv(RES/f"external_av1_{A}.csv",index=False)
    print("av1",len(rows))
LP=ROOT/"work/liveportrait"; LPN=50
def LPP(): P=PEOPLE(); return [P[round(k*(len(P)-1)/5)] for k in range(6)]
if STAGE=="export-lp":
    LP.mkdir(exist_ok=True)
    for c,i in LPP(): p=person(c,i,3); prof=profile(c,i); q=p["clips"][0]; np.savez(LP/f"in_{i}.npz",portrait=prof.texture,frames=source(c,i,q["clip"],prof)[:LPN])
    print("exported",[i for _,i in LPP()])
if STAGE=="score-lp":
    rows=[]
    for c,i in LPP():
        p=person(c,i,3); prof=profile(c,i); q=p["clips"][0]; x,L,fps=q["x"][:LPN],q["L"][:LPN],q["fps"]; S=source(c,i,q["clip"],prof)[:LPN]; X,det,_,R=session4(c,i); rn=LearnedRenderer(prof,R); z=np.load(LP/f"out_{i}.npz"); V={"LivePortrait":z["frames"]}
        for n in ("FaceRelay","FAP","PCA","Trioux"): V[n]=np.array([rn.render(s) for s in CODERS[n](X,det,fps,R,**SET[n])["y"][:LPN]])
        for n,F in V.items(): rows.append(dict(id=i,clip=q["clip"],coder=n,**evaluate(x,L,prof,F,fps),ssim=facessim(S,F,L,prof),**({"info":str(z["info"])} if n=="LivePortrait" else {})))
    pd.DataFrame(rows).to_csv(RES/"external_liveportrait.csv",index=False); print("scored",len(rows))
if STAGE=="timing":
    core=str(min(os.sched_getaffinity(0))); T=RES/"external_timing.json"; T.unlink(missing_ok=True); P=PEOPLE(); H=str(Path(__file__).resolve().parent/"baselines/timing.py")
    for rep in range(3):
        for c,i in (P[0],P[len(P)//2],P[-1]):
            for n in ("FaceRelay","FAP","PCA","Trioux","AV1"): subprocess.run(["taskset","-c",core,sys.executable,H,n,c,i,str(rep)],check=True,stderr=subprocess.DEVNULL)
    print("timing",len(json.loads(T.read_text())))
