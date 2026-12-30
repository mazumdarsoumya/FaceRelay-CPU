"""Compares freshly fitted models with the ones shipped in the package. Exit status 1 if any table differs by more than rounding.
The identifier hashes every bit, so last-digit rounding changes it. Streams therefore always need the shipped model file."""
from cod4 import *; from facerelay_cpu.block.model import rigid_model
import facerelay_cpu; H=Path(facerelay_cpu.__file__).parent
def gap(p,q):
    a,b=np.load(p),np.load(q); o={}
    for k in b.files:
        if b[k].dtype.kind in "fiu": o[k]=float(np.abs(a[k].astype(float)-b[k].astype(float)).max()/max(1.,np.abs(b[k].astype(float)).max())) if a[k].shape==b[k].shape else np.inf
        else: o[k]=0. if np.array_equal(a[k],b[k]) else np.inf
    return o
g=gap(ROOT/"work/basis4.npz",H/"renderer/portrait/data/basis_v4.npz") if set(np.load(H/"renderer/portrait/data/basis_v4.npz").files)<=set(np.load(ROOT/"work/basis4.npz").files) else dict(B=float(np.abs(np.load(ROOT/"work/basis4.npz")["B"]-np.load(H/"renderer/portrait/data/basis_v4.npz")["B"]).max()))
h=gap(ROOT/"work/m4/klt_dct_a0.5.npz",H/"block/data/rigid_v4.npz"); print("largest relative difference per table: basis",g,"codec model",h); print("identifiers: rebuilt",model("klt_dct_a0.5").identifier.hex(),"shipped",rigid_model().identifier.hex()); ok=max([*g.values(),*h.values()])<1e-8; print("models agree" if ok else "MODELS DIFFER"); sys.exit(0 if ok else 1)
