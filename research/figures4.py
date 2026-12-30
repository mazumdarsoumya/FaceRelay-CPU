import os, pathlib, matplotlib
def check_figure(*a, **k): pass
def apply_figure_style(sizes=(8,7.5,7)):
    matplotlib.rcParams.update({"font.size":sizes[0],"axes.labelsize":sizes[0],"xtick.labelsize":sizes[2],"ytick.labelsize":sizes[2],"legend.fontsize":sizes[1],"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"savefig.bbox":"tight"})
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
apply_figure_style(sizes=(8,7.5,7)); plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
ROOT=pathlib.Path(os.environ["FACERELAY_ROOT"]); O=pathlib.Path(os.environ["FACERELAY_FIGURES"]) if os.environ.get("FACERELAY_FIGURES") else pathlib.Path(__file__).resolve().parents[1]/"outputs/redrawn_figures"; O.mkdir(parents=True,exist_ok=True); NEW,OLD,CTL,RED="#0B5FA5","#B4540A","#5F5F5F","#2E8B7A"
def ci(a,seed=1): r=np.random.default_rng(seed); a=np.asarray(a); b=a[r.integers(0,len(a),(4000,len(a)))].mean(1); return np.percentile(b,[2.5,97.5])
# Fig 1 architecture
fig=plt.figure(figsize=(7.16,1.62)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-.6,100.6); ax.set_ylim(0,24); ax.axis("off")
def box(x,y,w,h,t,c="white",e="#333333"): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.7",fc=c,ec=e,lw=.8)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=7)
def arr(a,b): ax.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",lw=.9,color="#333333",shrinkA=0,shrinkB=0,mutation_scale=7))
S="#E6EFF7"; R="#EAF3EF"; y1,h1,y2,h2=12.6,7.6,.8,7.6
ax.text(0,22.4,"Sender (CPU)",fontsize=8,color=NEW,va="center"); ax.text(67.5,22.4,"Receiver (CPU)",fontsize=8,color="#1F6B5E",va="center")
X=[(0,8.5,"Video\nframe"),(10.6,11.4,"Face\nLandmarker"),(24.1,13.9,"37 controls\nminus reference"),(40.1,9.9,"Block\ntransform"),(52.1,12.9,"Quantizer,\nentropy coder")]
for x,w,t in X: box(x,y1,w,h1,t,S)
for (x,w,_),(x2,_,_) in zip(X,X[1:]): arr((x+w,y1+h1/2),(x2,y1+h1/2))
Y=[(52.1,12.9,"Self-contained\ndatagram","white","#333333"),(67.5,10.8,"Lossy, late,\nreordered","white",OLD),(80.4,9.2,"Decode or\nhold state",R,"#333333"),(91.7,8.3,"Linear\nbasis",R,"#333333")]
for x,w,t,c,e in Y: box(x,y2,w,h2,t,c,e)
for a_,b_ in zip(Y,Y[1:]): arr((a_[0]+a_[1],y2+h2/2),(b_[0],y2+h2/2))
arr((58.5,y1),(58.5,y2+h2)); arr((95.85,y2+h2),(95.85,y1)); box(91.7,y1,8.3,h1,"Image\nwarp",R); box(79,y1,10.6,h1,"Reference\nportrait",R); arr((89.6,y1+h1/2),(91.7,y1+h1/2))
ax.text(0,4.6,"Session setup, sent once: reference state, block length,\nframe rate, model identifier",fontsize=7,va="center",color="#444444")
fig.savefig(O/"architecture.pdf",bbox_inches=matplotlib.transforms.Bbox([[0,0],[7.16,1.62]])); check_figure(fig,O/"architecture.pdf",final_width_in=7.16,min_pt=6.5,pictures=False)
# Fig 2 rate-distortion on 48 unseen people
def rd4(): return pd.concat([pd.read_csv(f) for f in sorted((ROOT/"results").glob("test4_codec_*.csv*"))])
c=rd4(); g=c.groupby(["m","s"])[["net","expr","geom"]].mean(); g["expr"]*=1000
fig,axs=plt.subplots(2,1,figsize=(3.45,3.35),layout="constrained",sharex=True)
K=[("klt_dct_a0.5",NEW,"o","-","Proposed, 3 frames"),("klt_dct_a0","#6BA3D6","D","--","Unweighted transform"),("dct_only_a0",RED,"^","-.","Temporal transform only"),("scalar_diff_a0",OLD,"s",":","Scalar, same framing")]
for ax,k,yl,top in ((axs[0],"expr","Expr. MAE (×10⁻³)",16),(axs[1],"geom","Mesh error (×10⁻³)",6.4)):
    for m,col,mk,ls,lab in K: a=g.loc[m]; ax.plot(a.net,a[k],ls,marker=mk,ms=3.6,color=col,lw=1.2,label=lab)
    h=g[g.index.get_level_values(0).str.match(r"reduced K31 b[56] f2")]; ax.plot(h.net,h[k],"*",ms=8,color="#7A4FA3",label="Half-rate update",ls="none"); a=g.loc[("klt_dct_a0.5 G5",2)]; ax.plot(a.net,a[k],"v",ms=6,mfc="white",mec=NEW,mew=1.2,label="Proposed, 5 frames",ls="none")
    f=g.loc[("klt_dct_a0.5",2)]; ax.plot(f.net,f[k],"o",ms=9,mfc="none",mec="black",mew=1.1,label="Frozen setting",ls="none"); ax.set_ylabel(yl); ax.set_ylim(0,top); ax.set_xlim(3.4,6.7); ax.grid(alpha=.25,lw=.5)
axs[1].set_xlabel("Rate with IPv4 and UDP headers (kbps)"); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncols=2,fontsize=7,columnspacing=.9,handlelength=2.4)
fig.savefig(O/"rate_distortion.pdf"); check_figure(fig,O/"rate_distortion.pdf",final_width_in=3.5,min_pt=6.5,pictures=False); plt.close(fig)
# Fig 3 equal total delay
n=pd.concat([pd.read_csv(f) for f in sorted((ROOT/"results").glob("test4_net_*.csv*"))]); I=n.groupby(["cond","m","budget","id"]).concealed.mean()*100
fig,axs=plt.subplots(1,1,figsize=(3.45,1.85),layout="constrained",squeeze=False); axs=axs[0]
for ax,cn,t in ((axs[0],"jitter100","Delay varies by 0 to 100 ms, no loss"),):
    for m,col,mk,ls,lab in (("V2.2",OLD,"s","-","Sequential"),("V2.2 refresh",CTL,"x","-.","Sequential, always refresh"),("proposed",NEW,"o","-","Proposed, 3 frames"),("proposed G1","#6BA3D6","D",":","Proposed, 1 frame"),("redundant",RED,"^","--","Proposed with redundancy")):
        B=[b for b in (60,100,140,200,260) if (cn,m,b) in I.index]; v=[I.loc[(cn,m,b)].values for b in B]; ax.plot(B,[x.mean() for x in v],ls,marker=mk,ms=4,color=col,lw=1.2,label=lab)
    ax.set_title(t,fontsize=7.5); ax.set_ylabel("Concealed (%)"); ax.margins(.05); ax.grid(alpha=.25,lw=.5); ax.set_ylim(-.03*ax.get_ylim()[1])
axs[0].set_xlabel("Total delay budget, capture to display (ms)"); axs[0].set_xticks([60,100,140,200,260]); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncols=2,fontsize=7,columnspacing=.9,handlelength=2.4)
fig.savefig(O/"delay.pdf"); check_figure(fig,O/"delay.pdf",final_width_in=3.5,min_pt=6.5,pictures=False); plt.close(fig)
# Fig 4 AV1 against the avatar
if (ROOT/"results/av1_summary4.csv").exists():
    import json; q=pd.read_csv(ROOT/"results/av1_summary4.csv",index_col=0); q["size"]=q["size"].astype(int); r=json.loads((ROOT/"results/av1_reference4.json").read_text())
    fig,axs=plt.subplots(2,1,figsize=(3.45,3.05),layout="constrained",sharex=True)
    for ax,k,z,ref,yl in ((axs[0],"nme_face",100,"U","Face error (%)"),(axs[1],"mouth_ap_corr",1,"Mc","Mouth correlation")):
        for (e,mk,ls),col in zip(((1,"s","-"),(2,"^","--"),(4,"v",":")),(OLD,"#8A6D1F",CTL)):
            for s,fill in ((128,True),(256,False)):
                a=q[(q.every==e)&(q["size"]==s)].sort_values("net_nokey"); ax.plot(a.net_nokey,a[k]*z,ls,marker=mk,ms=4,color=col,mfc=col if fill else "white",lw=1,label=f"AV1 {s}², "+{1:"full",2:"half",4:"quarter"}[e]+" rate")
        ax.plot(r["net"],r[ref],"*",ms=11,color=NEW,label="Proposed avatar",ls="none"); ax.set_ylabel(yl); ax.grid(alpha=.25,lw=.5); ax.set_xscale("log")
    axs[1].set_xlabel("Rate with headers, first frame excluded (kbps)"); axs[1].set_xticks([5,10,20,50]); axs[1].set_xticklabels(["5","10","20","50"]); axs[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncols=2,fontsize=7,columnspacing=.9,handlelength=2.4)
    fig.savefig(O/"av1.pdf"); check_figure(fig,O/"av1.pdf",final_width_in=3.5,min_pt=6.5,pictures=False); plt.close(fig)
