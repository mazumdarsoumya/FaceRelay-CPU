from v4 import *; import cv2, time, pandas as pd
from recon import observe, score, profile, crop_landmarks, F, corr
from facerelay_cpu.renderer.portrait.learned import LearnedRenderer
from facerelay_cpu.evaluation.metrics import blink_scores
def evaluate(x,L,prof,frames,fps):
    """x: raw source controls; L: source landmarks in video pixels; frames: output video"""
    src=crop_landmarks(L,prof); o,X,_=observe(frames,fps); r=score(src,o); t=np.arange(len(x))/fps; b=[blink_scores(x[:,k],X[:,k],t,.4) for k in (NAMES.index("eyeBlinkLeft"),NAMES.index("eyeBlinkRight"))]
    for k,n in (("source_events","bs"),("candidate_events","bo"),("matched_events","bm")): r[n]=sum(q[k] for q in b)
    c0=src[:,ST].mean(1);c1=o[:,ST].mean(1); r["centre_err"]=float(np.nanmean(np.linalg.norm(c0-c1,axis=1)/np.linalg.norm(src[:,33]-src[:,263],axis=1)))
    for k,n in enumerate(("yaw","pitch","roll")): r[n+"_corr"]=corr(x[:,NE+k],X[:,NE+k])
    r["lip_gap_mae"]=r["mouth_ap_mae"]; a,c=F(src,"mouth_aperture_normalized"),F(o,"mouth_aperture_normalized"); r["open_ratio"]=float(np.nanpercentile(c,95)/max(np.nanpercentile(a,95),1e-6)); r["closed_agree"]=float(np.nanmean((a<.03)==(c<.03)))
    return r
