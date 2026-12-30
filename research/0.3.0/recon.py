"""Source-to-output landmark evaluation helpers. Source landmarks come from the original frames, mapped into the reference crop."""
import sys; sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *; import cv2, time
from dataclasses import replace
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.renderer import ReferenceRenderer
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
from facerelay_cpu.evaluation.metrics import REGION_IDS, geometry_features, aligned_landmark_errors
CFG=PortraitConfig(width=256,height=256)
def profile(corpus,i): return ReferenceProfile.load(ROOT/f"work/profiles/{corpus}_{i}.npz")
def crop_landmarks(lm,prof):
    l,t,r,b=prof.metadata["source_crop"]; return (lm-[l,t])*(prof.size[0]/(r-l))
def render(prof,X,fps,cfg=CFG,cls=ReferenceRenderer,pose_ref=None,resets=None):
    X=X.copy()
    if pose_ref is not None: X[:,NE:]-=pose_ref
    out=[];ms=[]
    with cls(prof,CH,cfg) as r:
        for t,x in enumerate(X):
            out.append(r.render(SemanticState(x,round(t*1e6/fps)))); ms.append(r.last_timings["portrait_render_ms"])
    return np.array(out),np.array(ms)
def observe(frames,fps):
    L=[];X=[];ms=[]
    with FaceSemanticExtractor(select_channels("FULL",8,8)) as ex:
        for t,f in enumerate(frames):
            s=ex.extract(f,round(t*1e6/fps)); ok=ex.last_landmarks is not None
            L.append([[p.x*f.shape[1],p.y*f.shape[0]] for p in ex.last_landmarks] if ok else np.full((478,2),np.nan)); X.append(s.values[IX]); ms.append(ex.last_latency_ms)
    return np.array(L),np.array(X),np.array(ms)
F=lambda A,k: np.array([geometry_features(a)[k] if np.isfinite(a).all() else np.nan for a in A])
def corr(a,b):
    ok=np.isfinite(a)&np.isfinite(b); return float(np.corrcoef(a[ok],b[ok])[0,1]) if ok.sum()>5 and np.std(a[ok])>1e-9 and np.std(b[ok])>1e-9 else np.nan
def score(src,cand):
    """unaligned error in units of the source inter-ocular distance: both are in the same crop coordinates"""
    iod=np.linalg.norm(src[:,33]-src[:,263],axis=1); e=np.linalg.norm(src-cand,axis=2)/iod[:,None]
    r={"coverage":float(np.isfinite(e[:,0]).mean())}
    for k in ("face","mouth","eyes","brows"): r["nme_"+k]=float(np.nanmean(e[:,list(REGION_IDS[k])]))
    al=[aligned_landmark_errors(a,b)[0] if np.isfinite(a).all() and np.isfinite(b).all() else None for a,b in zip(src,cand)]
    for k in ("face","mouth","eyes","brows"): r["al_"+k]=float(np.nanmean([x[k+"_nme"] if x else np.nan for x in al]))
    for nm,k in (("mouth_ap","mouth_aperture_normalized"),("mouth_w","mouth_width_normalized"),("eye_l","eye_left_aperture_normalized"),("eye_r","eye_right_aperture_normalized")):
        a,b=F(src,k),F(cand,k); r[nm+"_mae"]=float(np.nanmean(abs(a-b))); r[nm+"_corr"]=corr(a,b)
    return r
