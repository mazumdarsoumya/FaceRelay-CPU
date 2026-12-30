"""PCA (Karhunen-Loeve) facial motion coder with temporal prediction. A literature-inspired baseline.

Principal components of facial parameters with predictive coding are described by Tao et al. (1999) and in US patent
6,069,631. The components here are fitted on the 24 fitting people only. Each control is first scaled by the study's
diagonal metric, K components are kept, and the receiver, refresh and framing are those of the FAP-inspired coder.
The patent's 16-frame DCT mode is left out: it needs 15 frames of delay, beyond the limit of 3 used for every coder."""
from fap_inspired import *; from fap_inspired import _M
def pca_model(K):
    if K not in _M:
        p=ROOT/f"work/m4/pca_{K}.npz"
        if not p.exists():
            RES=residuals(); w=scale_weights(RES); Z=np.concatenate(RES)*w; U=np.linalg.eigh(Z.T@Z/len(Z))[1][:,::-1][:,:K]; PredictiveModel.fit(w[:,None]*U,U.T/w,RES).save(p)
        _M[K]=PredictiveModel.load(p)
    return _M[K]
GRID=[dict(K=K,G=3,step=s,I=I) for K in (7,12,20,30) for s in range(7) for I in (1,3)]
def code_pca(x,det,fps,R,K,G,step,I): return run(pca_model(K),x,det,fps,R,G,step,I)
