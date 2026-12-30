"""0.4.0 CPU timing on one core: sender work and receiver work timed per frame in one process, plus the sustained rate of both together with file reading and writing. No camera, no display.
usage: taskset -c 0 python time4.py REP"""
import sys,os,json,time,resource,subprocess; import cv2,numpy as np
from cod4 import *; from recon import profile; from facerelay_cpu.renderer.portrait.learned import LearnedRenderer; from facerelay_cpu.renderer.portrait.prepare import prepare_reference
from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor; from facerelay_cpu.block import BlockReceiver; from facerelay_cpu.block.model import rigid_model
from recon import PortraitConfig
if len(sys.argv)==2:
    for s in (128,256,384,512):
        for c,i in TEST4()[::16]: subprocess.run([sys.executable,__file__,sys.argv[1],str(s),c,i],check=True,stderr=subprocess.DEVNULL)
    sys.exit()
rep,size,cor,i=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4]; cv2.setNumThreads(1); assert len(os.sched_getaffinity(0))==1
CF=select_channels("FULL",8,8); FN=[c.name for c in CF]; IXF=[FN.index(n) for n in NAMES]; p=person(cor,i,1); R=p["R"]; L0=p["L0"]
t=time.perf_counter(); pr=prepare_reference(ROOT/f"work/profiles/{cor}_{i}.png",PortraitConfig(width=size,height=size),use_cache=False); prep=(time.perf_counter()-t)*1e3
M=rigid_model(); ex=FaceSemanticExtractor(CF); rn=LearnedRenderer(pr.profile,R); en=BlockEncoder(CH37,3,2,R,model=M); rc=BlockReceiver(BlockDecoder(CH37,3,R,model=M)); P=[];E=[];D=[];V=[];S=[];Q=[]; n=0; buf=[]; last=np.zeros(3); pc=time.perf_counter
vw=cv2.VideoWriter(f"/tmp/t{rep}_{size}.mp4",cv2.VideoWriter_fourcc(*"mp4v"),30,(size,size)); W=pc()
for f in files(cor,i)[1:]:
    cap=cv2.VideoCapture(str(next((ROOT/f"data/{cor}/{i}").glob(f+".*"))))
    while n<600:
        a=pc(); ok,g=cap.read()
        if not ok: break
        g=cv2.cvtColor(g,cv2.COLOR_BGR2RGB); h,w=g.shape[:2]; b=pc(); st=ex.extract(g,round(n*1e6/30))
        if ex.last_landmarks: last=rigid(np.array([[[q.x*w,q.y*h] for q in ex.last_landmarks]]),L0)[0][0]
        c=pc(); buf.append(np.r_[st.values[IXF],last]); n+=1; S.append(c-a); P.append(c-b)
        if len(buf)==3:
            a=pc(); d=en.encode(np.array(buf)); b=pc(); rc.push(d); Y,_=rc.play(); c=pc(); buf=[]; E+=[(b-a)/3]*3; D+=[(c-b)/3]*3; S[-1]+=b-a
            for y in Y: a=pc(); im=rn.render(y); b=pc(); vw.write(im[...,::-1]); V.append(b-a); Q.append(pc()-a)
wall=pc()-W; vw.release(); ms=lambda v:float(np.mean(v)*1e3); p95=lambda v:float(np.percentile(v,95)*1e3)
r=dict(rep=rep,size=size,id=i,frames=n,input=f"{w}x{h}",perception=ms(P),perception_p95=p95(P),encode=ms(E),decode=ms(D),render=ms(V),render_p95=p95(V),sender=ms(S),sender_p95=p95(S),receiver=ms(D)+ms(Q),sender_fps=1e3/ms(S),receiver_fps=1e3/(ms(D)+ms(Q)),both_fps=n/wall,prep=prep,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
o=ROOT/"results/time4.json"; L=json.loads(o.read_text()) if o.exists() else []; L.append(r); o.write_text(json.dumps(L,indent=1)); print({k:round(v,2) if isinstance(v,float) else v for k,v in r.items()},flush=True)
