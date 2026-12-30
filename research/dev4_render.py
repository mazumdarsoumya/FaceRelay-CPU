from rec4 import *
B=np.load(ROOT/"work/basis4.npz")["B"]; P=SEL4[::4]; rows=[]
# relation between pose roll and in-plane landmark angle
A=[];Rr=[]
for c,i in FIT4:
    p=person(c,i,4)
    for q in p["clips"]: _,th=rigid(q["L"],p["L0"]); A+=list(np.degrees(th)); Rr+=list(q["x"][:,33]-p["R"][33])
print("in-plane angle per degree of roll:",round(float(np.dot(A,Rr)/np.dot(Rr,Rr)),3),"r",round(float(np.corrcoef(A,Rr)[0,1]),3))
np.savez(Path(__file__).resolve().parents[1]/"facerelay_cpu/renderer/portrait/data/basis_v4.npz",B=B,eyelid_gain=1.0,mouth_gain=1.0)
for c,i in P:
    p=person(c,i,2); prof=profile(c,i)
    for q in p["clips"]:
        for eg,mg,rg in ((1,1,0),(1,1,1),(1.3,1,1),(1.6,1,1),(2,1,1),(1.6,1.3,1)):
            R=LearnedRenderer(prof,p["R"],B,eg,mg,bool(rg)); fr=np.array([R.render(s) for s in q["x"]]); rows.append(dict(m=f"eye{eg} mouth{mg} rigid{rg}",id=i,ms=R.last_timings["render_ms"],**evaluate(q["x"],q["L"],prof,fr,q["fps"])))
d=pd.DataFrame(rows); g=d.groupby("m",sort=False).mean(numeric_only=True); s=d.groupby("m",sort=False)[["bs","bo","bm"]].sum(); g["blinkF1"]=2*s.bm/(s.bs+s.bo); g["recall"]=s.bm/s.bs
print(g[["al_face","al_mouth","al_eyes","nme_face","centre_err","mouth_ap_mae","mouth_ap_corr","mouth_w_corr","open_ratio","closed_agree","eye_l_corr","yaw_corr","pitch_corr","roll_corr","blinkF1","recall","ms"]].round(3).T.to_string())
