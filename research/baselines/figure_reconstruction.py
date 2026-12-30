"""Image strip: source, portrait, FaceRelay, Trioux-inspired, rate-matched AV1, LivePortrait. First and last person of the LivePortrait subset; frame with the widest mouth opening. No choice by appearance.
Contains information from CREMA-D, made available under the Open Database License 1.0."""
import sys; sys.argv=[sys.argv[0],"0","0"]; from pathlib import Path; sys.path[:0]=[str(Path(__file__).resolve().parent)]
from shared import *; from test4_recon import source,profile,LearnedRenderer; from av1_codec import encode; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.size":7,"pdf.fonttype":42})
D=json.loads((ROOT/"results/external_settings.json").read_text()); LP=ROOT/"work/liveportrait"; ids=sorted(p.stem[4:] for p in LP.glob("out_c*.npz")); fig,ax=plt.subplots(2,6,figsize=(3.45,1.32),gridspec_kw=dict(wspace=.03,hspace=.03))
for r,i in enumerate((ids[0],ids[-1])):
    p=person("crema2",i); prof=profile("crema2",i); q=p["clips"][0]; S=source("crema2",i,q["clip"],prof); t=int(q["x"][:50,NAMES.index("jawOpen")].argmax()); X,det,fps,R=session4("crema2",i); rn=LearnedRenderer(prof,R); s,f,crf=D["av1_rate"]; z,V,_,_=encode(np.concatenate([source("crema2",i,c["clip"],prof) for c in p["clips"]])[::f],s,fps/f,crf)
    im=[S[t],prof.texture]+[rn.render(CODERS[n](X,det,fps,R,**D["settings"][n])["y"][t]) for n in ("FaceRelay","Trioux")]+[V[t//f],np.load(LP/f"out_{i}.npz")["frames"][t]]
    for k,(a,n) in enumerate(zip(im,("Source","Portrait","FaceRelay","Trioux-insp.","AV1","LivePortrait"))):
        x=ax[r,k]; x.imshow(a,interpolation="bilinear"); x.set_xticks([]); x.set_yticks([]); [v.set_visible(False) for v in x.spines.values()]
        if r==0: x.set_title(n,fontsize=6.6,pad=2)
    print(i,q["clip"],t)
fig.subplots_adjust(left=.002,right=.998,top=.9,bottom=.005); O=Path(__file__).resolve().parents[2]/"outputs/private_figures"; O.mkdir(parents=True,exist_ok=True); fig.savefig(O/"external_reconstruction_comparison.pdf",dpi=300)   # shows corpus actors: do not commit
