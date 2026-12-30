from rec4 import *; from facerelay_cpu.evaluation.metrics import blink_events
B=np.load(ROOT/"work/basis4.npz")["B"]; rows=[];shown=0;tiles=[]
E2=[NAMES.index("eyeBlinkLeft"),NAMES.index("eyeBlinkRight")]
for c,i in SEL4[1::2]:
    p=person(c,i); prof=profile(c,i); n=0
    for q in p["clips"]:
        x=q["x"]; t=np.arange(len(x))/q["fps"]
        if n>=2 or not (x[:,E2].max(0)>.45).any(): continue
        n+=1; src=crop_landmarks(q["L"],prof)
        for eg in (1.0,1.4,1.8,2.4):
            R=LearnedRenderer(prof,p["R"],B,eg,1.3); fr=np.array([R.render(s) for s in x]); L,X,_=observe(fr,q["fps"])
            for k in E2:
                b=blink_scores(x[:,k],X[:,k],t,.4); j=int(x[:,k].argmax()); rows.append(dict(eg=eg,bs=b["source_events"],bo=b["candidate_events"],bm=b["matched_events"],peak_src=x[j,k],peak_out=X[max(j-2,0):j+3,k].max(),base_src=np.median(x[:,k]),base_out=np.median(X[:,k])))
            if eg==1.8 and shown<6:
                j=int(x[:,E2[0]].argmax()); y0=int(prof.points("eye_left_upper")[:,1].mean())-35; tiles.append(np.hstack([prof.texture[y0:y0+70,30:226],fr[j][y0:y0+70,30:226]])); shown+=1
d=pd.DataFrame(rows); g=d.groupby("eg").agg(dict(bs="sum",bo="sum",bm="sum",peak_src="mean",peak_out="mean",base_src="mean",base_out="mean")); g["P"]=g.bm/g.bo; g["Rc"]=g.bm/g.bs; g["F1"]=2*g.bm/(g.bs+g.bo); print(g.round(3).to_string()); cv2.imwrite(str(ROOT/"work/blink.png"),cv2.cvtColor(np.vstack(tiles),cv2.COLOR_RGB2BGR))
