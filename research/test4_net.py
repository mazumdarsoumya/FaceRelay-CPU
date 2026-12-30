"""Equal total delay on one shared channel per trial. The channel is a function of time (1 ms grid): loss state and extra delay. Every method samples it at its own send times."""
from cod4 import *; from net import replay,outages; k0,k1=int(sys.argv[1]),int(sys.argv[2])
COND=dict(clean=(0,0,0),loss2=(.02,0,0),loss5=(.05,0,0),loss10=(.10,0,0),burst5=(.05,100,0),burst10=(.10,100,0),jitter100=(0,0,100),mixed=(.05,100,60))
def trace(ms,loss,burst,jit,rng):
    lost=np.zeros(ms,bool)
    if burst and loss:
        t=0;bad=rng.random()<loss
        while t<ms: d=max(1,int(rng.exponential(burst if bad else burst*(1-loss)/loss))); lost[t:t+d]=bad; t+=d; bad=not bad
    elif loss: lost=rng.random(ms)<loss
    d=rng.uniform(0,jit,ms)/1000 if jit else np.zeros(ms); return np.where(lost,np.inf,d)
BUD=(60,100,140,200,260); rows=[]
for ip,(c,i) in enumerate(TEST4()[k0:k1],k0):
    x,det,fps,R=session4(c,i); n=len(x)//3*3; x,det=x[:n],det[:n]
    M={"V2.2":v22(x,fps),"V2.2 refresh":v22(x,fps,intra_interval=1),"scalar":code(x,det,fps,R,"scalar_diff_a0",3,2),"proposed":code(x,det,fps,R,"klt_dct_a0.5",3,2),"proposed G1":code(x,det,fps,R,"klt_dct_a0.5",1,2),"redundant":code(x,det,fps,R,"klt_dct_a0.5",3,2,3),"redundant G1":code(x,det,fps,R,"klt_dct_a0.5",1,2,3)}
    for ic,(cn,(l,b,j)) in enumerate(COND.items()):
        for s in range(20):
            tr=trace(int(n/fps*1000)+300,l,b,j,np.random.default_rng([20270131,ic,ip,s]))
            for m,r in M.items():
                G=r["G"]; send=np.rint((np.arange(len(r["size"]))*G+G-1)/fps*1000).astype(int); d=tr[send]
                for L in BUD:
                    margin=L/1000-(G-1)/fps-(G/fps if r.get("red") else 0)
                    if margin<0: continue
                    if r["kind"]==1: q=dict(r,x=x); y,st=replay(q,d,margin)
                    else: y,st=replay(r,d,margin)
                    e=np.abs(y[:,:34]-x[:,:34]); O,cen=outages(st,fps); rows.append((i,cn,s,m,L,e[:,:31].mean(),e[:,31:34].mean(),(st==1).mean(),O.mean() if len(O) else 0,O.max() if len(O) else 0,cen,np.isinf(d).mean(),(np.isfinite(d)&(d>margin)).mean()))
pd.DataFrame(rows,columns="id cond seed m budget expr pose concealed outage outage_max open_end lost late".split()).to_csv(ROOT/f"results/test4_net_{k0}.csv",index=False); print("trials",len(rows))
