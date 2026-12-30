"""Rendered and re-detected, 48 unseen people, first three motion clips each."""
from rec4 import *; from cod4 import code,v22; from recon import render,CFG,replace; from net import enc2; from facerelay_cpu.evaluation.metrics import ssim
k0,k1=int(sys.argv[1]),int(sys.argv[2]); cv2.setNumThreads(1); rows=[]
def source(c,i,s,prof):
    cap=cv2.VideoCapture(str(next((ROOT/f"data/{c}/{i}").glob(s+".*")))); l,t,r,b=prof.metadata["source_crop"]; M=np.float32([[256/(r-l),0,-l*256/(r-l)],[0,256/(b-t),-t*256/(b-t)]]); F=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        F.append(cv2.cvtColor(cv2.warpAffine(f,M,(256,256)),cv2.COLOR_BGR2RGB))
    return np.array(F)
def facessim(S,O,L,prof):
    src=crop_landmarks(L,prof); o=[]
    for t in range(0,len(S),6):
        lo=np.clip(src[t][SID].min(0).astype(int),0,255); hi=np.clip(src[t][SID].max(0).astype(int),1,256)
        if (hi-lo).min()>=24: o.append(ssim(S[t][lo[1]:hi[1],lo[0]:hi[0]],O[t][lo[1]:hi[1],lo[0]:hi[0]]))
    return float(np.mean(o)) if o else np.nan
if __name__=="__main__":
  for c,i in TEST4()[k0:k1]:
    p=person(c,i); prof=profile(c,i); R=p["R"]; x=np.concatenate([q["x"] for q in p["clips"]]); det=np.concatenate([q["det"] for q in p["clips"]]); fps=p["clips"][0]["fps"]; off=np.cumsum([0]+[len(q["x"]) for q in p["clips"]]); n=len(x); hold34=lambda y:np.concatenate((y,np.repeat(y[-1:],n-len(y),0))) if len(y)<n else y
    Y={m+f" s{s}":code(x,det,fps,R,m,3,s)["y"] for m,ss in (("klt_dct_a0.5",(2,4,5,6)),("klt_dct_a0",(5,6)),("scalar_diff_a0",(2,5,6))) for s in ss}
    o3=hold34(enc2(x[:n//3*3,:34],fps,R[:34])["y"]); o2=v22(x,fps)["y"]; rn=LearnedRenderer(prof,R); still=np.r_[R]
    for k,q in enumerate(p["clips"][:3]):
        a,b=off[k],off[k+1]; S=source(c,i,q["clip"],prof); L=q["L"]; xs=q["x"]
        def add(m,F): rows.append(dict(id=i,clip=q["clip"],m=m,**evaluate(xs,L,prof,F,fps),ssim=facessim(S,F,L,prof)))
        add("still",np.repeat(prof.texture[None],b-a,0)); add("uncoded",np.array([rn.render(s) for s in xs]))
        for m,y in Y.items(): add(m,np.array([rn.render(s) for s in y[a:b]]))
        nr=LearnedRenderer(prof,R,rigid=False); add("no rigid",np.array([nr.render(s) for s in Y["klt_dct_a0.5 s2"][a:b]]))
        add("0.3.0",render(prof,o3[a:b],fps,replace(CFG,jaw_gain=2.0),pose_ref=R[NE:34])[0]); add("V2.2",render(prof,o2[a:b],fps)[0]); add("source redetected",S)
    pd.DataFrame(rows).to_csv(ROOT/f"results/test4_recon_{k0}.csv",index=False)
  print("done",len(rows))
