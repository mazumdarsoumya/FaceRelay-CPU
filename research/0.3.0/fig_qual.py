"""Qualitative strip. Speaker and clip fixed by rule (first held-out GRID speaker, first motion clip); frames: least jaw opening, most jaw opening, strongest blink."""
from recon import *; from net import *
from PIL import Image,ImageDraw,ImageFont
i=TESTA[0]; prof=profile("grid",i);R=refstate("grid",i);s,x,_,fps=clips("grid",i)[0]; f=enc2(x,fps,R);v=enc1(x,fps); a,_=render(prof,f["y"],fps,replace(CFG,jaw_gain=2.0),pose_ref=R[NE:]); b,_=render(prof,v["y"],fps)
cap=cv2.VideoCapture(str(next((ROOT/f"data/grid/{i}").glob(s+".*")))); l,t,r,bb=prof.metadata["source_crop"]; M=np.float32([[256/(r-l),0,-l*256/(r-l)],[0,256/(bb-t),-t*256/(bb-t)]]);F=[]
while 1:
    ok,g=cap.read()
    if not ok:break
    F.append(cv2.cvtColor(cv2.warpAffine(g,M,(256,256)),cv2.COLOR_BGR2RGB))
k=[int(x[:,0].argmin()),int(x[:,0].argmax()),int(x[:,NAMES.index("eyeBlinkLeft")].argmax())]; print(i,s,k)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.size":7,"pdf.fonttype":42})
fig,ax=plt.subplots(3,4,figsize=(3.45,2.72),gridspec_kw=dict(wspace=.03,hspace=.03)); cols=[("Source",F),("Reference",[prof.texture]*len(F)),("V2.2",b),("Proposed",a)]
for q,row in enumerate(("Mouth closed","Mouth open","Blink")):
    for c,(n,G) in enumerate(cols):
        ax[q,c].imshow(G[k[q]]); ax[q,c].set_xticks([]); ax[q,c].set_yticks([]); [z.set_visible(False) for z in ax[q,c].spines.values()]
        if q==0: ax[q,c].set_title(n,fontsize=7.5,pad=2)
        if c==0: ax[q,c].set_ylabel(row,fontsize=7)
fig.subplots_adjust(left=.05,right=.995,top=.94,bottom=.005); fig.savefig(Path(__file__).resolve().parents[2]/"paper/ICMOCE2027/figures/qualitative.pdf",dpi=300)
