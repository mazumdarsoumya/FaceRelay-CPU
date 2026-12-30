"""Development only: ideal-code-length study of block transform designs on fit/selection speakers."""
from common import *; import itertools
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.geometry import SemanticGeometry
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from scipy.fft import dct,idct
S={i:session("grid",i) for i in FIT+SEL}; R={i:refstate("grid",i) for i in FIT+SEL}
allx=np.concatenate([S[i][0] for i in FIT]); mu=allx.mean(0)
def verts(g,x,iod): return g.target(dict(zip(NAMES,x)))[0][:N,:2]/iod
Ms=[]
for i in FIT:
    prof=ReferenceProfile.load(ROOT/f"work/profiles/grid_{i}.npz"); g=SemanticGeometry(prof,PortraitConfig(width=256,height=256)); N=prof.metadata["face_vertex_count"]
    iod=np.linalg.norm(prof.vertices[prof.groups["eye_left_upper"][0],:2]-prof.vertices[prof.groups["eye_right_upper"][-1],:2])
    for x in S[i][0][::300]:
        J=[]
        for c in range(34):
            h=.02 if c<NE else .5; a=x.copy();b=x.copy(); b[c]=min(b[c]+h,1 if c<NE else 90); a[c]=max(a[c]-h,0 if c<NE else -90); J.append((verts(g,b,iod)-verts(g,a,iod)).ravel()/(b[c]-a[c]))
        J=np.array(J); Ms.append(J@J.T/N)
M=np.mean(Ms,0); np.save(ROOT/"work/M_geom.npy",M)
if __name__=="__main__": print("geometry sensitivity (IOD per unit), sqrt diag:",{n:round(float(v),4) for n,v in zip(NAMES,np.sqrt(np.diag(M)))})
D=np.diag(np.r_[np.ones(NE)/NE,np.full(3,1/3/15**2)]) # semantic metric: coefficient units, pose per 15 deg
def fit(alpha,G):
    W=alpha*M/np.trace(M)+(1-alpha)*D/np.trace(D); w,V=np.linalg.eigh(W); H=V@np.diag(np.sqrt(w))@V.T; Hi=V@np.diag(1/np.sqrt(w))@V.T
    r=np.concatenate([S[i][0]-R[i] for i in FIT])@H
    U=np.linalg.eigh(r.T@r/len(r))[1][:,::-1]; T=H@U; Ti=U.T@Hi
    B=np.concatenate([(lambda y:y[:len(y)//G*G].reshape(-1,G,34))((S[i][0]-R[i])@T) for i in FIT]); C=dct(B,axis=1,norm="ortho"); return T,Ti,np.abs(C).mean(0)
def bits(q,b): # Laplacian ideal code length, scale b in steps
    th=np.exp(-1/np.maximum(b,.03)); q=np.abs(q); p0=1-np.exp(-.5/np.maximum(b,.03)); p=np.where(q==0,p0,(np.exp(-(q-.5)/np.maximum(b,.03))-np.exp(-(q+.5)/np.maximum(b,.03)))/2); return -np.log2(np.maximum(p,2**-20))
def run(ids,m,G,step,dz,ref=True):
    T,Ti,sc=m; out=[]
    for i in ids:
        x=S[i][0]; r=R[i] if ref else mu; n=len(x)//G*G; C=dct(((x[:n]-r)@T).reshape(-1,G,34),axis=1,norm="ortho"); q=np.sign(C)*np.floor(np.abs(C)/step+dz)
        b=bits(q,sc/step).sum((1,2)); rec=(idct(q*step,axis=1,norm="ortho").reshape(-1,34)@Ti)+r; rec[:,:NE]=rec[:,:NE].clip(0,1)
        B=np.ceil(b/8+.5)+5; out.append((np.abs(rec[:,:NE]-x[:n,:NE]).mean(),np.abs(rec[:,NE:]-x[:n,NE:]).mean(),b.sum()/n*25/1000,B.sum()*8/n*25/1000,(B+28).sum()*8/n*25/1000))
    return np.mean(out,0)
from facerelay_cpu.streaming.sender import Sender; from facerelay_cpu.config import CodecConfig; from facerelay_cpu.decoder.direct import DirectMotionDecoder; from facerelay_cpu.perception.semantic_state import SemanticState
def scl(ids,**k):
    o=[]
    for i in ids:
        x=S[i][0]; cfg=CodecConfig(fps=25,**k); ch=select_channels("EXPRESSION_POSE",cfg.quant_bits,cfg.pose_bits); a=Sender(ch,cfg); d=DirectMotionDecoder(ch,cfg); pb=0;by=0;Y=[]
        for t,v in enumerate(x):
            e=a.encode(SemanticState(v,t*40000)); pb+=len(e.packet.payload); by+=len(e.data); Y.append(d.step(t,t*40000,e.packet).state.values)
        Y=np.array(Y); n=len(x); o.append((np.abs(Y-x)[:,:NE].mean(),np.abs(Y-x)[:,NE:].mean(),pb*8/n*25/1000,by*8/n*25/1000,(by+28*n)*8/n*25/1000))
    return np.mean(o,0)
if __name__=="__main__":
    print("cols: exprMAE poseMAE payload packet transport kbps")
    for k in (dict(),dict(smoothing="none"),dict(intra_interval=1),dict(quant_bits=4,pose_bits=6),dict(quant_bits=5,pose_bits=7),dict(quant_bits=8,pose_bits=8)): print(k,scl(SEL,**k).round(4))
    for G in (1,2,3,5,8):
        for al in (0,.5,.9):
            m=fit(al,G)
            for st in (.01,.02,.03,.045): print(G,al,st,run(SEL,m,G,st,.4).round(4))
    for ref in (True,False): print("ref",ref,run(SEL,fit(.5,5),5,.02,.4,ref).round(4))
