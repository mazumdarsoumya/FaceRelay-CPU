"""Video -> cached semantic states and 478 landmarks, MediaPipe Face Landmarker on CPU."""
import sys, json, time
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
CH=select_channels("FULL",8,8)
def run(video,out,stride=1):
    if out.exists(): return
    cap=cv2.VideoCapture(str(video)); fps=cap.get(cv2.CAP_PROP_FPS); X=[];D=[];L=[];T=[];i=0
    with FaceSemanticExtractor(CH) as ex:
        while True:
            ok,f=cap.read()
            if not ok: break
            if i%stride==0:
                h,w=f.shape[:2]; s=ex.extract(cv2.cvtColor(f,cv2.COLOR_BGR2RGB),round(i*1e6/fps))
                X.append(s.values); D.append(s.detected); T.append(ex.last_latency_ms)
                L.append([[p.x*w,p.y*h] for p in ex.last_landmarks] if ex.last_landmarks else np.full((478,2),np.nan))
            i+=1
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,x=np.array(X,np.float32),det=np.array(D),lm=np.array(L,np.float32),ms=np.array(T,np.float32),fps=fps,size=(w,h),stride=stride)
if __name__=="__main__":
    corpus,ids,shard,nsh,stride=sys.argv[1],sys.argv[2].split(","),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
    cv2.setNumThreads(1); vids=[v for i in ids for v in sorted((Path(__import__("os").environ["FACERELAY_ROOT"])/f"data/{corpus}/{i}").glob("*.[mf][pl]*"))]
    t=time.time()
    for v in vids[shard::nsh]:
        try: run(v,(Path(__import__("os").environ["FACERELAY_ROOT"])/f"feat{stride if stride>1 else ''}/{corpus}/{v.parent.name}/{v.stem}.npz"),stride)
        except Exception as e: print("FAIL",v,repr(e),flush=True)
    print("done",len(vids[shard::nsh]),time.time()-t)
