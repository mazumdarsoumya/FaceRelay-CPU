"""Qualitative strip from GRID (CC BY 4.0). Person and clip fixed by rule: first selection speaker, first motion clip. Frames: least and most jaw opening, strongest blink, largest head shift."""
from test4_recon import *; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.size":7,"pdf.fonttype":42})
c,i=SEL4[0]; p=person(c,i,1); prof=profile(c,i); R=p["R"]; q=p["clips"][0]; x=q["x"]; n=len(x)//3*3; S=source(c,i,q["clip"],prof); fps=q["fps"]
a=LearnedRenderer(prof,R); y=code(x[:n],q["det"][:n],fps,R,"klt_dct_a0.5",3,2)["y"]; o=render(prof,enc2(x[:n,:34],fps,R[:34])["y"],fps,replace(CFG,jaw_gain=2.0),pose_ref=R[NE:34])[0]
k=[int(x[:n,0].argmin()),int(x[:n,0].argmax()),int(x[:n,NAMES.index("eyeBlinkLeft")].argmax()),int(np.hypot(x[:n,34],x[:n,35]).argmax())]; print(c,i,q["clip"],k)
fig,ax=plt.subplots(3,4,figsize=(3.45,2.72),gridspec_kw=dict(wspace=.03,hspace=.03)); k=[k[1],k[2],k[3]]
for r,(row,t) in enumerate(zip(("Mouth open","Blink","Head shifted"),k)):
    for j,(name,im) in enumerate((("Source",S[t]),("Portrait",prof.texture),("Hand-tuned",o[t]),("Proposed",a.render(y[t])))):
        z=ax[r,j]; z.imshow(im); z.set_xticks([]); z.set_yticks([]); [v.set_visible(False) for v in z.spines.values()]
        if r==0: z.set_title(name,fontsize=7.5,pad=2)
        if j==0: z.set_ylabel(row,fontsize=7)
fig.subplots_adjust(left=.05,right=.995,top=.94,bottom=.005); O=Path(__file__).resolve().parents[1]/"outputs/private_figures"; O.mkdir(parents=True,exist_ok=True); fig.savefig(O/"qualitative.pdf",dpi=300)   # shows a corpus speaker: do not commit
