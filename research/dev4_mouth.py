from rec4 import *
B=np.load(ROOT/"work/basis4.npz")["B"]; rows=[]
for c,i in SEL4[::3]:
    p=person(c,i,2); prof=profile(c,i)
    for q in p["clips"]:
        for mg in (1,1.3,1.6,2.0):
            R=LearnedRenderer(prof,p["R"],B,1.4,mg); fr=np.array([R.render(s) for s in q["x"]]); rows.append(dict(mg=mg,**evaluate(q["x"],q["L"],prof,fr,q["fps"])))
g=pd.DataFrame(rows).groupby("mg").mean(numeric_only=True); print(g[["al_mouth","mouth_ap_mae","mouth_ap_corr","mouth_w_mae","open_ratio","closed_agree","nme_mouth"]].round(4).to_string())
