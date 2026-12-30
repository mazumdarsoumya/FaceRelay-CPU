"""Per-frame codec CPU cost, V2.2 against SCL2, alternating order, one core."""
from net import *; import time
x,_,fps=session("grid","s13"); R=refstate("grid","s13"); o={k:[] for k in ("v22_enc","v22_dec","fr_enc","fr_dec","frr_enc","frr_dec")}
for rep in range(5):
    for n in (("v22","fr","frr") if rep%2 else ("frr","fr","v22")):
        if n=="v22":
            cfg=CodecConfig(fps=fps); s=Sender(CH,cfg); d=DirectMotionDecoder(CH,cfg); S=[SemanticState(v,round(t*1e6/fps)) for t,v in enumerate(x)]
            a=time.perf_counter(); E=[s.encode(q) for q in S]; b=time.perf_counter(); [d.step(t,e.packet.timestamp_us,Packet.from_bytes(e.data)) for t,e in enumerate(E)]; c=time.perf_counter()
        else:
            red=3 if n=="frr" else 0; e=BlockEncoder(CH,3,1,R,red); d=BlockDecoder(CH,3,R,red); a=time.perf_counter(); E=[e.encode(x[i:i+3]) for i in range(0,len(x)//3*3,3)]; b=time.perf_counter(); [d.decode(p,k) for k,p in enumerate(E)]; c=time.perf_counter()
        o[n+"_enc"].append((b-a)/len(x)*1000); o[n+"_dec"].append((c-b)/len(x)*1000)
r={k:float(np.median(v)) for k,v in o.items()}; (ROOT/"results/codec_time.json").write_text(json.dumps(dict(ms_per_frame=r,frames=len(x),repeats=5),indent=1)); print(r)
