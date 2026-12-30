from v4 import *
from facerelay_cpu.renderer.portrait.learned import features
B=np.load(ROOT/"work/basis4.npz")["B"]; V=B.shape[1]//2
def verts(x,p,off):
    """model mesh in eye distances: with rigid motion, and without"""
    d=(features(x,p["R"])@B).reshape(len(x),V,2)+off; s=np.exp(x[:,36]-p["R"][36]); a=-np.radians(x[:,33]-p["R"][33]); c,z=np.cos(a),np.sin(a)
    return np.stack([d[...,0]*c[:,None]-d[...,1]*z[:,None],d[...,0]*z[:,None]+d[...,1]*c[:,None]],-1)*s[:,None,None]+(x[:,34:36])[:,None],d
