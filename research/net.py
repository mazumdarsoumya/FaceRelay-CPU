"""Codec runs with real serialized packets, and an exact packet-level impairment replay.

The replay reproduces the receivers' acceptance rules without re-decoding: SCL1 accepts a dependent packet only while
synchronized; SCL2 accepts any block. verify() checks the replay against the real decoders."""
from common import *
from facerelay_cpu.block import *; from facerelay_cpu.block.model import BlockModel, default_model
from facerelay_cpu.config import CodecConfig; from facerelay_cpu.streaming.sender import Sender; from facerelay_cpu.decoder.direct import DirectMotionDecoder
from facerelay_cpu.streaming.packet import PacketType, Packet; from facerelay_cpu.perception.semantic_state import SemanticState
UDPIP=28
def enc1(x,fps,**k):
    cfg=CodecConfig(fps=fps,**k); ch=select_channels("EXPRESSION_POSE",cfg.quant_bits,cfg.pose_bits); s=Sender(ch,cfg); d=DirectMotionDecoder(ch,cfg); P=[];Y=[];I=[];pay=[]
    for t,v in enumerate(x):
        us=round(t*1e6/fps); e=s.encode(SemanticState(v,us)); P.append(e.data); pay.append(len(e.packet.payload)); I.append(e.packet.kind in (PacketType.INTRA,PacketType.RAW_FLOAT)); Y.append(d.step(t,us,e.packet).state.values)
    return dict(kind=1,pk=P,y=np.array(Y),intra=np.array(I),pay=np.array(pay),size=np.array([len(p) for p in P]),G=1,fps=fps,x=x,cfg=cfg,ch=ch)
def enc2(x,fps,ref,G=3,step=1,red=0,model=None,dz=.4):
    model=model or default_model(); e=BlockEncoder(CH,G,step,ref,red,dz,model); d=BlockDecoder(CH,G,ref,red,model); n=len(x)//G*G; x=x[:n]; P=[];Y=[];Z=[]
    for b in range(n//G):
        p=e.encode(x[b*G:b*G+G]); P.append(p); _,y,z=d.decode(p,b); Y.append(y)
        if b: Z.append(z if z is not None else np.zeros_like(y))
    Z.append(np.zeros((G,34))); s=np.array([len(p) for p in P])
    return dict(kind=2,pk=P,y=np.concatenate(Y),z=np.concatenate(Z),red=red,pay=s-5,size=s,G=G,fps=fps,x=x,ref=e.reference)
def rates(r):
    n=len(r["x"]); k=lambda b:float(b)*8/(n/r["fps"])/1000
    return dict(payload_kbps=k(r["pay"].sum()),packet_kbps=k(r["size"].sum()),transport_kbps=k(r["size"].sum()+UDPIP*len(r["size"])),datagrams_per_s=len(r["size"])/(n/r["fps"]),mean_datagram_bytes=float(r["size"].mean()))
def err(y,x): e=np.abs(y-x); return float(e[:,:NE].mean()),float(e[:,NE:].mean())
def channel(times,rng,loss=0,jitter=0,reorder=0,burst_ms=0,fps=25):
    """returns extra delay in s per datagram, inf when lost. burst_ms>0: continuous-time two-state (Gilbert) losses with that mean outage."""
    n=len(times); lost=np.zeros(n,bool)
    if burst_ms and loss:
        t=-rng.exponential(1)*0; bad=rng.random()<loss; iv=[]; end=times[-1]+1; mb=burst_ms/1000; mg=mb*(1-loss)/loss
        while t<end:
            d=rng.exponential(mb if bad else mg)
            if bad: iv.append((t,t+d))
            t+=d; bad=not bad
        for a,b in iv: lost|=(times>=a)&(times<b)
    elif loss: lost=rng.random(n)<loss
    d=rng.uniform(0,2*jitter,n)/1000 if jitter else np.zeros(n)
    if reorder: d+=np.where(rng.random(n)<reorder,rng.uniform(1,3,n)/fps,0)
    return np.where(lost,np.inf,d)
def replay(r,delay,playout=.06):
    """delay per datagram -> output states, status per frame (0 ok, 1 concealed, 2 repaired)"""
    G=r["G"]; n=len(r["x"])
    if r["kind"]==1:
        got=delay<=playout+1e-9; ok=np.zeros(n,bool); sync=False
        I=r["intra"]
        for t in range(n):
            sync=bool(got[t] and (I[t] or sync)); ok[t]=sync
        idx=np.maximum.accumulate(np.where(ok,np.arange(n),-1)); y=np.where(idx[:,None]>=0,r["y"][np.maximum(idx,0)],0.); return y,np.where(ok,0,1)
    B=n//G; ext=G/r["fps"] if r["red"] else 0; got=delay<=playout+ext+1e-9; rep=np.zeros(B,bool)
    if r["red"]: rep[:-1]=(~got[:-1])&(delay[1:]<=playout+1e-9)
    y=np.empty((n,r["y"].shape[1])); st=np.empty(n,int); last=r["ref"]
    for b in range(B):
        s=slice(b*G,b*G+G)
        if got[b]: y[s]=r["y"][s];st[s]=0;last=y[s][-1]
        elif rep[b]: y[s]=r["z"][s];st[s]=2;last=y[s][-1]
        else: y[s]=last;st[s]=1
    return y,st
def outages(st,fps):
    c=np.r_[0,(st==1).astype(int),0]; a=np.flatnonzero(np.diff(c)==1); b=np.flatnonzero(np.diff(c)==-1); L=(b-a)/fps*1000; cens=bool(len(b) and b[-1]==len(st)); return L,cens
def verify(r,delay,playout=.06):
    y,st=replay(r,delay,playout)
    if r["kind"]==1:
        d=DirectMotionDecoder(r["ch"],r["cfg"]); Y=[d.step(t,round(t*1e6/r["fps"]),Packet.from_bytes(p) if delay[t]<=playout+1e-9 else None).state.values for t,p in enumerate(r["pk"])]
        return np.allclose(np.array(Y),y,atol=0)
    if r["red"]==0:
        rc=BlockReceiver(BlockDecoder(CH,r["G"],r["ref"],0,r.get("model")));Y=[]
        for b,p in enumerate(r["pk"]):
            if delay[b]<=playout+1e-9: rc.push(p)
            Y.append(rc.play()[0])
        return np.array_equal(np.concatenate(Y),y)
    ext=r["G"]/r["fps"]; T=np.arange(len(r["pk"]))*ext; ev=sorted((T[b]+delay[b],b) for b in range(len(T)) if np.isfinite(delay[b])); rc=BlockReceiver(BlockDecoder(CH,r["G"],r["ref"],r["red"]));Y=[];k=0
    for b in range(len(T)):
        while k<len(ev) and ev[k][0]<=T[b]+ext+playout+1e-9: rc.push(r["pk"][ev[k][1]]);k+=1
        Y.append(rc.play()[0])
    return np.array_equal(np.concatenate(Y),y)
def mean_loss(r,seeds,playout=.06,key=0,**k):
    T=(np.arange(len(r["size"]))+1)*r["G"]/r["fps"]; o=[]
    for s in range(seeds):
        d=channel(T,np.random.default_rng([20270131,key,s]),fps=r["fps"],**k); y,st=replay(r,d,playout); L,c=outages(st,r["fps"]); e=err(y,r["x"])
        o.append(dict(expr_mae=e[0],pose_mae=e[1],concealed=float((st==1).mean()),repaired=float((st==2).mean()),outage_ms=float(L.mean()) if len(L) else 0.,outage_max_ms=float(L.max()) if len(L) else 0.,censored=c,realized_loss=float(np.isinf(d).mean()),late=float(((d>playout)&np.isfinite(d)).mean())))
    return o
