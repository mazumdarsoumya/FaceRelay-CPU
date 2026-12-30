from v4 import *; from net import enc1; import pandas as pd
from facerelay_cpu.block import BlockEncoder,BlockDecoder; from facerelay_cpu.block.model import BlockModel,rigid_channels,STEPS
CH37=rigid_channels(); MODELS={}
def model(n):
    if n not in MODELS: MODELS[n]=BlockModel.load(ROOT/f"work/m4/{n}.npz")
    return MODELS[n]
def code(x,det,fps,R,m,G=3,step=1,red=0):
    """real datagrams; the tail is padded by the encoder, only true frames are returned; detection masks are coded"""
    n=len(x); pad=-n%G; X=np.concatenate((x,np.repeat(x[-1:],pad,0))); K=np.concatenate((det,np.repeat(det[-1:],pad))); e=BlockEncoder(CH37,G,step,R,red,model=model(m)); d=BlockDecoder(CH37,G,R,red,model(m)); S=[];Y=[];Z=[]
    for b in range(len(X)//G):
        p=e.encode(X[b*G:b*G+G],K[b*G:b*G+G]); S.append(len(p)); _,y,z=d.decode(p,b); Y.append(y)
        if b: Z.append(z if z is not None else y*0)
    Z.append(Y[-1]*0); return dict(kind=2,y=np.concatenate(Y),z=np.concatenate(Z),n=n,size=np.array(S),pay=np.array(S)-5,G=G,fps=fps,x=x,red=red,ref=e.reference)
def v22(x,fps,**k):
    r=enc1(x[:,:34],fps,**k); r["n"]=len(x); return r
def stat(r):
    n=r["n"]; k=8/(n/r["fps"])/1000; e=np.abs(r["y"][:n,:34]-r["x"][:n,:34]); o=dict(expr=e[:,:31].mean(),pose=e[:,31:34].mean(),pay=r["pay"].sum()*k,net=(r["size"].sum()+28*len(r["size"]))*k)
    if r["y"].shape[1]==37: q=np.abs(r["y"][:n,34:]-r["x"][:n,34:]); o.update(shift=q[:,:2].mean(),scale=q[:,2].mean())
    return o
def session4(c,i):
    p=person(c,i); return np.concatenate([q["x"] for q in p["clips"]]),np.concatenate([q["det"] for q in p["clips"]]),p["clips"][0]["fps"],p["R"]
