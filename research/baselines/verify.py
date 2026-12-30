"""The fast replay must equal receivers that read real datagrams in arrival order. Development people only."""
from shared import *; from facerelay_cpu.block import BlockReceiver
S=json.loads((ROOT/"results/external_settings.json").read_text())["settings"]; n=0
for ip,(c,i) in enumerate(SEL4[::6]):
    x,det,fps,R=session4(c,i)
    for name in ("FAP","PCA"):
        for I in (1,3,10):
            s=dict(S[name],I=I); r=CODERS[name](x,det,fps,R,**s); m=fap_model() if name=="FAP" else pca_model(s["K"])
            for ic,v in enumerate(COND.values()):
                d=trace(int(len(x)/fps*1000)+300,*v,np.random.default_rng([ip,ic]))[np.rint(sends(r)*1000).astype(int)]; y,bad=replay(r,playable(r,d,140)); rc=PredictiveReceiver(m,s["G"],s["step"],R,I); a=sends(r)+d; o=sorted((t,b) for b,t in enumerate(a) if np.isfinite(t)); j=0; Y=[]
                for b in range(len(a)):
                    pt=b*s["G"]/fps+.14
                    while j<len(o) and o[j][0]<=pt+1e-9: rc.push(r["pk"][o[j][1]]); j+=1
                    Y.append(rc.play()[0])
                assert np.allclose(np.concatenate(Y)[:len(x)],y,atol=0,rtol=0),(name,I,ic); n+=1
print("replay equals the receiver in",n,"runs")
