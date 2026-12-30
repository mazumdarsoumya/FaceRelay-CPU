"""Paced two-process run over real UDP sockets on one machine: sender reads a file at capture pace, receiver plays out at a fixed deadline. No camera, no display."""
import socket,struct,sys,time,json,os,multiprocessing as mp; from cod4 import *; import cv2
from recon import profile; from facerelay_cpu.renderer.portrait.learned import LearnedRenderer
from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
from facerelay_cpu.block import BlockReceiver
CF=select_channels("FULL",8,8); FN=[c.name for c in CF]; IXF=[FN.index(n) for n in NAMES]
def sender(cor,i,port,core,t0,go,out,step,frames):
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1); p=person(cor,i,1); L0=p["L0"]; e=BlockEncoder(CH37,3,step,p["R"],model=BlockModel.load(MODEL)); s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); F=[]
    for f in files(cor,i)[1:]:
        cap=cv2.VideoCapture(str(next((ROOT/f"data/{cor}/{i}").glob(f+".*")))); fps=cap.get(5)
        while True:
            ok,g=cap.read()
            if not ok: break
            F.append(cv2.cvtColor(g,cv2.COLOR_BGR2RGB))
    F=F[:frames]; ex=FaceSemanticExtractor(CF); ex.extract(F[0],0); h,w=F[0].shape[:2]; go.set(); time.sleep(.5); t0.value=T=time.time()+.3; buf=[];lat=[];late=0;last=np.zeros(3)
    for k,f in enumerate(F):
        c=T+k/fps; d=c-time.time()
        if d>0: time.sleep(d)
        st=ex.extract(f,round((k+1)*1e6/fps))
        if ex.last_landmarks: last=rigid(np.array([[[q.x*w,q.y*h] for q in ex.last_landmarks]]),L0)[0][0]
        buf.append(np.r_[st.values[IXF],last])
        if len(buf)==3: s.sendto(e.encode(np.array(buf)),("127.0.0.1",port)); buf=[]
        lat.append((time.time()-c)*1e3)
    out.put(("send",lat,len(F),fps))
def receiver(cor,i,port,core,t0,go,out,frames,fps,margin):
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1); p=person(cor,i,1); R=LearnedRenderer(profile(cor,i),p["R"]); rc=BlockReceiver(BlockDecoder(CH37,3,p["R"],model=BlockModel.load(MODEL))); s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.bind(("127.0.0.1",port)); s.setblocking(False); R.render(p["R"]); go.wait()
    while t0.value==0: time.sleep(.005)
    T=t0.value; lat=[];miss=0;conc=0;arr=[]
    def pump():
        while True:
            try: rc.push(s.recv(4096)); arr.append(time.time())
            except BlockingIOError: return
    for b in range(frames//3):
        due=T+(b*3+2)/fps+margin
        while time.time()<due: pump(); time.sleep(min(.002,max(due-time.time(),0)))
        pump(); Y,st=rc.play(); conc+=3*(st=="concealed")
        for j,y in enumerate(Y):
            d=due+j/fps
            while time.time()<d: pump(); time.sleep(min(.001,max(d-time.time(),0)))
            R.render(y); e=(time.time()-(T+(b*3+j)/fps))*1e3; lat.append(e); miss+=time.time()>d+1/fps
    out.put(("recv",lat,miss,conc))
MODEL=Path(__file__).resolve().parents[1]/"facerelay_cpu/block/data/rigid_v4.npz"
if __name__=="__main__":
    step=int(sys.argv[1]); res=[]; CS=sorted(os.sched_getaffinity(0)); assert len(CS)>1,"needs two cores"; mp.set_start_method("spawn")
    for n,(cor,i) in enumerate(TEST4()[::12]):
        fps=person(cor,i,1)["clips"][0]["fps"]; tot=sum(len(q["x"]) for q in person(cor,i)["clips"]); N=min(tot//3*3,750)
        for margin in (.04,.06):
            t0=mp.Value("d",0); go=mp.Event(); out=mp.Queue(); port=47200+n*2+int(margin>.05); a=mp.Process(target=receiver,args=(cor,i,port,CS[-1],t0,go,out,N,fps,margin)); b=mp.Process(target=sender,args=(cor,i,port,CS[0],t0,go,out,step,N)); a.start(); time.sleep(1.5); b.start(); r=dict((v[0],v[1:]) for v in (out.get(),out.get())); a.join(); b.join()
            pc=lambda v:[float(q) for q in np.percentile(v,[50,95,99])]; res.append(dict(id=i,margin_ms=margin*1e3,frames=N,fps=fps,seconds=N/fps,sender_ms=pc(r["send"][0]),capture_to_render_ms=pc(r["recv"][0]),render_deadline_misses=r["recv"][1],concealed_frames=r["recv"][2])); print(res[-1],flush=True)
    (ROOT/"results/live4.json").write_text(json.dumps(res,indent=1))
