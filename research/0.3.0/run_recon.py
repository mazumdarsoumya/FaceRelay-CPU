"""E3: source-to-output reconstruction on held-out identities. Rendered/decoded frames are re-analysed by the landmarker."""
from recon import *; from net import *; import pandas as pd, subprocess, tempfile
from facerelay_cpu.evaluation.baseline_v21.renderer import ReferenceRenderer as V21; from facerelay_cpu.evaluation.baseline_v21.config import PortraitConfig as C21
corpus,ids,nclip,out=sys.argv[1],sys.argv[2].split(","),int(sys.argv[3]),sys.argv[4]; cv2.setNumThreads(1)
FRC=replace(CFG,jaw_gain=2.0); rows=[]
CODECS={} if corpus!="grid" else {f"{n} crf{q}":(e,q) for n,e,qs in (("H.264",["-c:v","libx264","-preset","medium","-tune","zerolatency"],(51,45,40,34)),("HEVC",["-c:v","libx265","-preset","medium","-tune","zerolatency","-x265-params","log-level=error"],(51,45,40,34)),("AV1",["-c:v","libsvtav1","-preset","8","-svtav1-params","pred-struct=1"],(63,55,46,36))) for q in qs}
def crops(i,s,prof):
    cap=cv2.VideoCapture(str(next((ROOT/f"data/{corpus}/{i}").glob(s+".*")))); l,t,r,b=prof.metadata["source_crop"]; F=[]
    M=np.float32([[256/(r-l),0,-l*256/(r-l)],[0,256/(b-t),-t*256/(b-t)]])
    while True:
        ok,f=cap.read()
        if not ok: break
        F.append(cv2.cvtColor(cv2.warpAffine(f,M,(256,256),flags=cv2.INTER_AREA if (r-l)>256 else cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB))
    return np.array(F)
def add(m,i,s,src,cand,fps,**k):
    L,X,_=observe(cand,fps); rows.append(dict(corpus=corpus,id=i,clip=s,m=m,**score(src,L),**k)); return X
from facerelay_cpu.evaluation.metrics import blink_scores
for i in ids:
    prof=profile(corpus,i); R=refstate(corpus,i); C=clips(corpus,i); fps=C[0][3]; x=np.concatenate([c[1] for c in C]); off=np.cumsum([0]+[len(c[1]) for c in C])
    v,fr,low,fre=enc1(x,fps),enc2(x,fps,R),enc2(x,fps,R,step=4),enc2(x,fps,R,red=3)
    pad=lambda r:np.concatenate((r["y"],x[len(r["y"]):]))
    T=lambda r:(np.arange(len(r["size"]))+1)*r["G"]/fps
    lo=lambda r:(lambda y:np.concatenate((y,x[len(y):])))(replay(r,channel(T(r),np.random.default_rng([20270131,99,0]),loss=.05,fps=fps))[0])
    streams={"V2.2":(pad(v),CFG,None),"V2.2 codec, FR renderer":(pad(v),FRC,R[NE:]),"FR":(pad(fr),FRC,R[NE:]),"FR low":(pad(low),FRC,R[NE:]),"Uncoded, FR renderer":(x,FRC,R[NE:]),"V2.2 loss5":(lo(v),FRC,R[NE:]),"FR loss5":(lo(fr),FRC,R[NE:])}
    srcs=[crops(i,c[0],prof) for c in C] if CODECS else [crops(i,c[0],prof) for c in C[:nclip]]
    for k in range(nclip):
        s=C[k][0]; src=crop_landmarks(load(corpus,i,s)["lm"].astype(float),prof); a,b=off[k],off[k+1]; tm=np.arange(b-a)/fps
        X=add("Static portrait",i,s,src,np.repeat(prof.texture[None],b-a,0),fps)
        for m,(Y,c,pr) in streams.items():
            f,ms=render(prof,Y[a:b],fps,c,pose_ref=pr); X=add(m,i,s,src,f,fps); bl=[blink_scores(x[a:b,NAMES.index(n)],X[:,NAMES.index(n)],tm,.4) for n in ("eyeBlinkLeft","eyeBlinkRight")]
            rows[-1].update(blink_src=sum(q["source_events"] for q in bl),blink_out=sum(q["candidate_events"] for q in bl),blink_match=sum(q["matched_events"] for q in bl),ms=float(ms.mean()),ssim_face=np.nan)
            for ax,nm in enumerate(("yaw","pitch","roll")): rows[-1][nm+"_corr"]=corr(x[a:b,NE+ax],X[:,NE+ax])
        f,_=render(prof,pad(v)[a:b],fps,C21(width=256,height=256),V21); add("V2.1 renderer",i,s,src,f,fps)
        L,X0,_=observe(srcs[k],fps); rows.append(dict(corpus=corpus,id=i,clip=s,m="Source crop re-detected",**score(src,L)))
    if CODECS:
        full=np.concatenate(srcs); dur=len(full)/fps
        for m,(e,q) in CODECS.items():
            with tempfile.TemporaryDirectory() as d:
                enc={"H.264":"h264","HEVC":"hevc","AV1":"obu"}[m.split()[0]]; t=time.perf_counter()
                subprocess.run(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","256x256","-r",str(fps),"-i","-",*e,"-crf",str(q),"-g","300","-pix_fmt","yuv420p","-threads","1",f"{d}/a.{enc}"],input=full.tobytes(),check=True,stderr=subprocess.DEVNULL); te=time.perf_counter()-t
                size=Path(f"{d}/a.{enc}").stat().st_size
                raw=subprocess.run(["ffmpeg","-v","error","-i",f"{d}/a.{enc}","-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout; dec=np.frombuffer(raw,np.uint8).reshape(-1,256,256,3); assert len(dec)==len(full),(m,len(dec),len(full))
            for k in range(nclip): add(m,i,C[k][0],crop_landmarks(load(corpus,i,C[k][0])["lm"].astype(float),prof),dec[off[k]:off[k+1]],fps,kbps=size*8/dur/1000,transport_kbps=(size+28*len(full))*8/dur/1000,enc_ms=te/len(full)*1000)
    pd.DataFrame(rows).to_csv(ROOT/f"results/recon_{out}.csv",index=False); print(i,flush=True)
