"""LivePortrait with the official network code and pretrained weights, CPU inference only. It is a neural renderer, not a
codec, so no bitrate is given: motion goes from the source frame straight into the generator.

Official parts: src/modules and the base_models weights of KwaiVGI/LivePortrait (MIT licence, pinned revisions in
research/protocols/PROTOCOL_EXTERNAL_BASELINES.md). Adapted: the InsightFace detector is replaced by the study's own crop, so that source and
driving frames share one coordinate frame and the non-commercial detector weights are not needed; motion is absolute, with
the same person in portrait and driving video; stitching, retargeting and paste-back are off; output 512 is scaled to 256.

usage (torch environment): liveportrait_cpu.py IN.npz OUT.npz THREADS   with LIVEPORTRAIT=folder holding code/ and w/
IN.npz: portrait HxWx3, frames TxHxWx3 (RGB uint8, 256)"""
import os; os.environ["CUDA_VISIBLE_DEVICES"]=""
import sys,time,json,resource; from pathlib import Path; H=Path(os.environ["LIVEPORTRAIT"]); sys.path.insert(0,str(H/"code"))
import numpy as np,torch,yaml,cv2
from src.modules.appearance_feature_extractor import AppearanceFeatureExtractor as F_; from src.modules.motion_extractor import MotionExtractor as M_; from src.modules.warping_network import WarpingNetwork as W_; from src.modules.spade_generator import SPADEDecoder as G_
from src.utils.camera import headpose_pred_to_degree as deg,get_rotation_matrix as rot
assert not torch.cuda.is_available(); n=int(sys.argv[3]); torch.set_num_threads(n); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
P=yaml.safe_load((H/"code/src/config/models.yaml").read_text())["model_params"]; t0=time.perf_counter()
def net(c,name,f): m=c(**P[name+"_params"]); m.load_state_dict(torch.load(H/f"w/{f}.pth",map_location="cpu",weights_only=True)); return m.eval()
F,M,W,G=net(F_,"appearance_feature_extractor","appearance_feature_extractor"),net(M_,"motion_extractor","motion_extractor"),net(W_,"warping_module","warping_module"),net(G_,"spade_generator","spade_generator"); load=time.perf_counter()-t0
T=lambda im:torch.from_numpy(im.astype(np.float32)/255).permute(2,0,1)[None]
def points(k,kp=None): kp=(k["kp"] if kp is None else kp).reshape(1,21,3); x=(kp@rot(deg(k["pitch"]),deg(k["yaw"]),deg(k["roll"]))+k["exp"].reshape(1,21,3))*k["scale"][...,None]; x[...,:2]+=k["t"][:,None,:2]; return x
d=np.load(sys.argv[1]); O=[];Tm=[];Tg=[]
with torch.inference_mode():
    s=T(d["portrait"]); t0=time.perf_counter(); f=F(s); ks=M(s); xs=points(ks); prep=time.perf_counter()-t0
    for fr in d["frames"]:
        a=time.perf_counter(); xd=points(M(T(fr)),ks["kp"]); b=time.perf_counter(); y=G(feature=W(f,kp_source=xs,kp_driving=xd)["out"]); y=(y[0].permute(1,2,0).clamp(0,1).numpy()*255).astype(np.uint8); O.append(cv2.resize(y,(256,256),interpolation=cv2.INTER_AREA)); c=time.perf_counter(); Tm.append(b-a);Tg.append(c-b)
info=dict(threads=n,frames=len(O),load_s=load,portrait_s=prep,motion_ms=float(np.mean(Tm)*1e3),render_ms=float(np.mean(Tg)*1e3),p95_ms=float(np.percentile(np.add(Tm,Tg),95)*1e3),fps=len(O)/float(np.sum(Tm)+np.sum(Tg)),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,weights_mb=sum(p.stat().st_size for p in (H/"w").glob("*.pth"))/1e6,torch=torch.__version__); np.savez_compressed(sys.argv[2],frames=np.array(O),info=json.dumps(info)); print(json.dumps(info))
