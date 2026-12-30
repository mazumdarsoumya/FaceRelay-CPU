from dev_rd import *; import sys
def geo(ids,rec):
    o=[]
    for i in ids:
        prof=ReferenceProfile.load(ROOT/f"work/profiles/grid_{i}.npz"); g=SemanticGeometry(prof,PortraitConfig(width=256,height=256)); N=prof.metadata["face_vertex_count"]
        iod=np.linalg.norm(prof.vertices[prof.groups["eye_left_upper"][0],:2]-prof.vertices[prof.groups["eye_right_upper"][-1],:2]); x,y=rec(i)
        o.append(np.mean([np.linalg.norm(verts2(g,a,N)-verts2(g,b,N),axis=1).mean()/iod for a,b in zip(x[::12],y[::12])]))
    return np.mean(o)
def verts2(g,x,N): return g.target(dict(zip(NAMES,x)))[0][:N,:2]
def rec(i,m,G,step,dz):
    T,Ti,sc=m; x=S[i][0]; n=len(x)//G*G; C=dct(((x[:n]-R[i])@T).reshape(-1,G,34),axis=1,norm="ortho"); q=np.sign(C)*np.floor(np.abs(C)/step+dz); y=(idct(q*step,axis=1,norm="ortho").reshape(-1,34)@Ti)+R[i]; y[:,:NE]=y[:,:NE].clip(0,1); return x[:n],y
print("alpha step dz | expr pose payload_ideal | mesh err x1000")
for al in (0,.25,.5,.9):
    m=fit(al,5)
    for st in (.006,.01,.018,.03):
        for dz in ((.4,) if al else (.3,.4,.5)):
            r=run(SEL,m,5,st,dz); print(al,st,dz,r[:3].round(4),round(1000*geo(SEL,lambda i:rec(i,m,5,st,dz)),3))
