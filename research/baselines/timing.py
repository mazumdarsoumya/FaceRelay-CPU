"""One coder, one person, one core: 600 frames from file to rendered 256x256 file. AV1: encode and decode at its rate-matched setting."""
import sys; N_,C_,I_,REP=sys.argv[1:5]; sys.argv=[sys.argv[0],"0","0"]
from shared import *; import os,time,resource,cv2; from recon import profile; cv2.setNumThreads(1); assert len(os.sched_getaffinity(0))==1
SET=json.loads((ROOT/"results/external_settings.json").read_text()); pc=time.perf_counter; r=dict(coder=N_,id=I_,rep=int(REP))
vids=[next((ROOT/f"data/{C_}/{I_}").glob(f+".*")) for f in files(C_,I_)[1:]]
if N_=="AV1":
    from av1_codec import encode; from test4_recon import source; prof=profile(C_,I_); F=np.concatenate([source(C_,I_,s,prof) for s in files(C_,I_)[1:]])[:600]; s,f,q=SET["av1_rate"]; z,D,te,td=encode(F[::f],s,30/f,q,1); r.update(frames=len(F),encode=te/len(F)*1e3,decode=td/len(F)*1e3,both_fps=len(F)/(te+td),rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024)
else:
    from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor; from facerelay_cpu.renderer.portrait.learned import LearnedRenderer
    S=SET["settings"][N_]; p=person(C_,I_,1); R=p["R"]; L0=p["L0"]; CF=select_channels("FULL",8,8); FN=[c.name for c in CF]; IXF=[FN.index(n) for n in NAMES]; ex=FaceSemanticExtractor(CF); rn=LearnedRenderer(profile(C_,I_),R); f=S.get("f",1)
    if N_ in ("FAP","PCA"): m=fap_model() if N_=="FAP" else pca_model(S["K"]); G=S["G"]; en=PredictiveEncoder(m,G,S["step"],R,S["I"]); de=PredictiveReceiver(m,G,S["step"],R,S["I"]); enc=lambda X:en.encode(X,[1]*G); dec=lambda d:(de.push(d),de.play()[0])[1]
    else:
        from facerelay_cpu.block import BlockReceiver
        if N_=="Trioux": keep,m=trioux_model(S["K"],S["b"],f); G=GROUP[f]; st=2
        else: m=model("klt_dct_a0.5"); G=S["G"]; st=S["step"]; keep=np.ones(37,bool)
        en=BlockEncoder(CH37,G,st,R,model=m); rc=BlockReceiver(BlockDecoder(CH37,G,R,model=m)); enc=lambda X:en.encode(np.where(keep,X,R)); dec=lambda d:(rc.push(d),rc.play()[0])[1]
    n=0; buf=[]; last=np.zeros(3); P=[];E=[];D=[];V=[]; prev=None; vw=cv2.VideoWriter(f"/tmp/x{os.getpid()}.mp4",cv2.VideoWriter_fourcc(*"mp4v"),30,(256,256)); W=pc()
    def show(y):
        a=pc(); im=rn.render(y); V.append(pc()-a); vw.write(im[...,::-1])
    for v in vids:
        cap=cv2.VideoCapture(str(v))
        while n<600:
            ok,g=cap.read()
            if not ok: break
            if n%f==0:
                g=cv2.cvtColor(g,cv2.COLOR_BGR2RGB); h,w=g.shape[:2]; a=pc(); s=ex.extract(g,round(n*1e6/30))
                if ex.last_landmarks: last=rigid(np.array([[[q.x*w,q.y*h] for q in ex.last_landmarks]]),L0)[0][0]
                buf.append(np.r_[s.values[IXF],last]); P.append(pc()-a)
            n+=1
            if len(buf)==G:
                a=pc(); d=enc(np.array(buf)); b=pc(); Y=dec(d); D.append(pc()-b); E.append(b-a); buf=[]
                for y in Y:
                    if f>1 and prev is not None:
                        for j in range(1,f): show(prev+(y-prev)*j/f)
                    show(y); prev=y
    wall=pc()-W; vw.release(); os.unlink(f"/tmp/x{os.getpid()}.mp4"); ms=lambda v:float(np.mean(v)*1e3); r.update(frames=n,landmarks=float(np.sum(P)/n*1e3),encode=float(np.sum(E)/n*1e3),decode=float(np.sum(D)/n*1e3),render=ms(V),render_p95=float(np.percentile(V,95)*1e3),landmarks_p95=float(np.percentile(P,95)*1e3),both_fps=n/wall,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
o=ROOT/"results/external_timing.json"; L=json.loads(o.read_text()) if o.exists() else []; L.append(r); o.write_text(json.dumps(L,indent=1))
