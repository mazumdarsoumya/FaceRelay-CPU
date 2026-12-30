"""The fast replay must equal the real SCL2 receiver, for the 37-control streams, plain and redundant."""
from cod4 import *; from net import replay; from facerelay_cpu.block import BlockReceiver
k=0
for c,i in TEST4()[::4]:
    x,det,fps,R=session4(c,i); n=len(x)//3*3; x,det=x[:n],det[:n]
    for G,red in ((3,0),(1,0),(3,3),(1,3)):
        r=code(x,det,fps,R,"klt_dct_a0.5",G,2,red); e=BlockEncoder(CH37,G,2,R,red,model=model("klt_dct_a0.5")); P=[e.encode(x[b*G:b*G+G],det[b*G:b*G+G]) for b in range(n//G)]; rng=np.random.default_rng(k); d=np.where(rng.random(len(P))<.08,np.inf,rng.uniform(0,.12,len(P))); m=.05; ext=G/fps if red else 0; T=np.arange(len(P))*G/fps
        rc=BlockReceiver(BlockDecoder(CH37,G,R,red,model("klt_dct_a0.5"))); ev=sorted((T[b]+d[b],b) for b in range(len(P)) if np.isfinite(d[b])); j=0; Y=[]
        for b in range(len(P)):
            while j<len(ev) and ev[j][0]<=T[b]+ext+m+1e-9: rc.push(P[ev[j][1]]); j+=1
            Y.append(rc.play()[0])
        assert np.array_equal(np.concatenate(Y),replay(r,d,m)[0]),(i,G,red); k+=1
print("replay equals the real receiver in",k,"runs")
