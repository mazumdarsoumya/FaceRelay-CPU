"""E4: sustained end-to-end CPU pipeline. Use taskset to restrict cores. One process, sequential stages, no live camera."""
from recon import *; from facerelay_cpu.block import *; import resource, os, psutil
from facerelay_cpu.renderer.portrait.prepare import prepare_reference
size,label=int(sys.argv[1]),sys.argv[2]; cores=len(os.sched_getaffinity(0)); cv2.setNumThreads(cores)
cfg=PortraitConfig(width=size,height=size,jaw_gain=2.0); out=[]
for i in ("s13","s20","s30"):
    t0=time.perf_counter(); pr=prepare_reference(ROOT/f"work/profiles/grid_{i}.png",cfg,use_cache=False); prep=(time.perf_counter()-t0)*1000; R=refstate("grid",i)
    t0=time.perf_counter(); ex=FaceSemanticExtractor(CH); init=(time.perf_counter()-t0)*1000
    enc=BlockEncoder(CH,3,1,R); rc=BlockReceiver(BlockDecoder(CH,3,R)); rn=ReferenceRenderer(pr.profile,CH,cfg); st={k:[] for k in ("video_decode","perception","encode","decode","render","video_encode")}
    vw=cv2.VideoWriter(f"/tmp/{label}.mp4",cv2.VideoWriter_fourcc(*"mp4v"),25,(size,size)); n=0; buf=[]; W=time.perf_counter(); C=time.process_time()
    for s,*_ in clips("grid",i)[:4]:
        cap=cv2.VideoCapture(str(next((ROOT/f"data/grid/{i}").glob(s+".*"))))
        while True:
            a=time.perf_counter(); ok,f=cap.read()
            if not ok: break
            f=cv2.cvtColor(f,cv2.COLOR_BGR2RGB); b=time.perf_counter(); x=ex.extract(f,round(n*4e4)); c=time.perf_counter(); st["video_decode"].append(b-a); st["perception"].append(c-b); buf.append(x.values); n+=1
            if len(buf)==3:
                a=time.perf_counter(); p=enc.encode(np.array(buf)); b=time.perf_counter(); rc.push(p); Y,_=rc.play(); c=time.perf_counter(); st["encode"].append((b-a)/3); st["decode"].append((c-b)/3); buf=[]
                for q,y in enumerate(Y):
                    y=y.copy(); y[NE:]-=R[NE:]; a=time.perf_counter(); im=rn.render(SemanticState(y,round((n-3+q)*4e4))); b=time.perf_counter(); vw.write(im[...,::-1]); c=time.perf_counter(); st["render"].append(b-a); st["video_encode"].append(c-b)
    wall=time.perf_counter()-W; cpu=time.process_time()-C; vw.release(); ex.close()
    tot=[np.array(st[k])*1000 for k in st]
    out.append(dict(size=size,cores=cores,id=i,frames=n,fps=n/wall,cpu_util=cpu/wall,prep_ms=prep,init_ms=init,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,**{k+"_mean":float(np.mean(v)*1000) for k,v in st.items()},**{k+"_p95":float(np.percentile(v,95)*1000) for k,v in st.items()},**{k+"_median":float(np.median(v)*1000) for k,v in st.items()}))
(ROOT/f"results/time_{label}.json").write_text(json.dumps(out,indent=1)); print(size,cores,round(np.mean([o["fps"] for o in out]),2),[round(np.mean([o[k+"_mean"] for o in out]),2) for k in st])
