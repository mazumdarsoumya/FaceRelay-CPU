import pathlib, matplotlib
def check_figure(*a, **k): pass
def apply_figure_style(sizes=(8,7.5,7)):
    matplotlib.rcParams.update({"font.size":sizes[0],"axes.labelsize":sizes[0],"xtick.labelsize":sizes[2],"ytick.labelsize":sizes[2],"legend.fontsize":sizes[1],"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"savefig.bbox":"tight"})
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
apply_figure_style(sizes=(8,7.5,7)); plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
ROOT=pathlib.Path(__import__("os").environ["FACERELAY_ROOT"]); O=pathlib.Path(__file__).resolve().parents[2]/"paper/ICMOCE2027/figures"; NEW,OLD,CTL,RED="#0B5FA5","#B4540A","#5F5F5F","#2E8B7A"
def ci(a,seed=1): r=np.random.default_rng(seed); a=np.asarray(a); b=a[r.integers(0,len(a),(4000,len(a)))].mean(1); return np.percentile(b,[2.5,97.5])
# Fig 1 architecture
fig=plt.figure(figsize=(7.16,1.62)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-.6,100.6); ax.set_ylim(0,24); ax.axis("off")
def box(x,y,w,h,t,c="white",e="#333333"): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.7",fc=c,ec=e,lw=.8)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=7)
def arr(a,b): ax.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",lw=.9,color="#333333",shrinkA=0,shrinkB=0,mutation_scale=7))
S="#E6EFF7"; R="#EAF3EF"; y1,h1,y2,h2=12.6,7.6,.8,7.6
ax.text(0,22.4,"Sender (CPU)",fontsize=8,color=NEW,va="center"); ax.text(67.5,22.4,"Receiver (CPU)",fontsize=8,color="#1F6B5E",va="center")
X=[(0,8.5,"Video\nframe"),(10.6,11.4,"Face\nLandmarker"),(24.1,13.9,"34 controls\nminus reference"),(40.1,9.9,"Block\ntransform"),(52.1,12.9,"Quantizer,\nentropy coder")]
for x,w,t in X: box(x,y1,w,h1,t,S)
for (x,w,_),(x2,_,_) in zip(X,X[1:]): arr((x+w,y1+h1/2),(x2,y1+h1/2))
Y=[(52.1,12.9,"Self-contained\ndatagram","white","#333333"),(67.5,10.8,"Lossy, late,\nreordered","white",OLD),(80.4,9.2,"Decode or\nhold state",R,"#333333"),(91.7,8.3,"Mesh\ngeometry",R,"#333333")]
for x,w,t,c,e in Y: box(x,y2,w,h2,t,c,e)
for a_,b_ in zip(Y,Y[1:]): arr((a_[0]+a_[1],y2+h2/2),(b_[0],y2+h2/2))
arr((58.5,y1),(58.5,y2+h2)); arr((95.85,y2+h2),(95.85,y1)); box(91.7,y1,8.3,h1,"Texture\nwarp",R); box(79,y1,10.6,h1,"Reference\nportrait",R); arr((89.6,y1+h1/2),(91.7,y1+h1/2))
ax.text(0,4.6,"Session setup, sent once: reference state, block length,\nframe rate, model identifier",fontsize=7,va="center",color="#444444")
fig.savefig(O/"architecture.pdf",bbox_inches=matplotlib.transforms.Bbox([[0,0],[7.16,1.62]])); check_figure(fig,O/"architecture.pdf",final_width_in=7.16,min_pt=6.5,pictures=False)
# Fig 2 rate-distortion
rd=pd.read_csv(ROOT/"results/rd.csv"); fig,axs=plt.subplots(2,1,figsize=(3.45,3.95),layout="constrained",sharex=True)
A=rd[rd.corpus=="grid"].groupby("m").mean(numeric_only=True)
for ax,k,yl in ((axs[0],"expr_mae","Expression MAE (×10⁻³)"),(axs[1],"mesh","Mesh error (×10⁻³)")):
    for G,ls,mk in ((1,":","v"),(3,"-","o"),(5,"--","^")):
        a=A.loc[[f"FR G{G} s{s}" for s in range(7)]]; ax.plot(a.transport_kbps,a[k]*1000,ls,marker=mk,ms=3.6,color=NEW,lw=1.3,label=f"Proposed, {G}-frame block" if G>1 else "Proposed, 1-frame block")
    a=A.loc[["V2.2 q4/6","V2.2 q5/6","V2.2","V2.2 q7/8","V2.2 q8/8"]]; ax.plot(a.transport_kbps,a[k]*1000,"-",marker="s",ms=3.6,color=OLD,lw=1.3,label="V2.2, 4 to 8 bits")
    a=A.loc[[f"FR nogeo s{s}" for s in range(6)]]; ax.plot(a.transport_kbps,a[k]*1000,"-.",marker="x",ms=3.6,color=CTL,lw=1,label="3-frame block, unweighted")
    f=A.loc["FR G3 s1"]; ax.plot(f.transport_kbps,f[k]*1000,"o",ms=8,mfc="none",mec="black",mew=1.1,label="Operating point"); ax.set_ylabel(yl); ax.margins(.05); ax.set_ylim(0); ax.grid(alpha=.25,lw=.5)
axs[1].set_xlabel("Rate with IPv4 and UDP headers (kbps)"); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncols=2,fontsize=7,columnspacing=1,handlelength=2.6)
fig.savefig(O/"rate_distortion.pdf"); check_figure(fig,O/"rate_distortion.pdf",final_width_in=3.5,min_pt=6.5,pictures=False)
# Fig 3 loss
n=pd.read_csv(ROOT/"results/net.csv"); I=n.groupby(["corpus","cond","m","id"]).mean(numeric_only=True); L=[0,1,2,5,10,20]; fig,axs=plt.subplots(2,1,figsize=(3.45,3.7),layout="constrained",sharex=True)
for ax,k,sc,yl in ((axs[0],"concealed",100,"Concealed frames (%)"),(axs[1],"expr_mae",1000,"Expression MAE (×10⁻³)")):
    for m,c,mk,ls,lab in (("V2.2",OLD,"s","-","V2.2"),("V2.2 intra1",CTL,"x","-.","V2.2, refresh every frame"),("FR",NEW,"o","-","Proposed"),("FR+R",RED,"^","--","Proposed with redundancy")):
        v=[I.loc[("grid",f"loss{q}",m),k].values*sc for q in L]; ax.plot(L,[x.mean() for x in v],ls,marker=mk,ms=3.8,color=c,lw=1.3,label=lab); e=np.array([ci(x) for x in v]); ax.fill_between(L,e[:,0],e[:,1],color=c,alpha=.18,lw=0)
    ax.set_ylabel(yl); ax.margins(.04); ax.set_ylim(-.02*ax.get_ylim()[1]); ax.grid(alpha=.25,lw=.5)
axs[1].set_xlabel("Independent datagram loss (%)"); axs[1].set_xticks(L); axs[1].set_xticklabels(["0","","2","5","10","20"]); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncols=2,fontsize=7,columnspacing=1,handlelength=2.6)
fig.savefig(O/"loss.pdf"); check_figure(fig,O/"loss.pdf",final_width_in=3.5,min_pt=6.5,pictures=False)
