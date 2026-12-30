"""AV1 over size, frame rate and quality, 24 unseen people (every second one). The whole session is coded; two clips are scored after upscaling and frame repetition."""
from test4_recon import *; import subprocess,tempfile; rows=[]
def enc(F,size,fps,crf):
    with tempfile.TemporaryDirectory() as d:
        inp=np.array([cv2.resize(f,(size,size),interpolation=cv2.INTER_AREA) for f in F]) if size!=256 else F; o=f"{d}/a.mkv"
        subprocess.run(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{size}x{size}","-r",f"{fps:.5f}","-i","-","-c:v","libsvtav1","-preset","6","-svtav1-params","pred-struct=1","-crf",str(crf),"-g","100000","-pix_fmt","yuv420p",o],input=inp.tobytes(),check=True,stderr=subprocess.DEVNULL)
        z=np.array([int(v) for v in subprocess.run(["ffprobe","-v","error","-select_streams","v","-show_entries","packet=size","-of","csv=p=0",o],capture_output=True,text=True).stdout.replace(",","").split()])
        raw=subprocess.run(["ffmpeg","-v","error","-i",o,"-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout; D=np.frombuffer(raw,np.uint8).reshape(-1,size,size,3); assert len(D)==len(inp)==len(z),(len(D),len(inp),len(z)); return z,D
for c,i in TEST4()[::2][k0:k1]:
    p=person(c,i); prof=profile(c,i); fps=p["clips"][0]["fps"]; S=[source(c,i,q["clip"],prof) for q in p["clips"]]; off=np.cumsum([0]+[len(s) for s in S]); F=np.concatenate(S); T=len(F)/fps
    for size in (128,192,256):
        for f in (1,2,4):
            for crf in (40,50,58,63):
                z,D=enc(F[::f],size,fps/f,crf); per=max(1,3//f); nd=int(np.ceil(len(z)/per)); r=dict(size=size,every=f,crf=crf,media=z.sum()*8/T/1000,media_nokey=z[1:].sum()*8/T/1000,net_nokey=(z[1:].sum()+28*nd)*8/T/1000,net=(z.sum()+28*nd)*8/T/1000,key_bytes=int(z[0]),seconds=T)
                for k in (0,1):
                    q=p["clips"][k]; idx=np.arange(off[k],off[k+1])//f; O=np.array([cv2.resize(D[j],(256,256),interpolation=cv2.INTER_CUBIC) if size!=256 else D[j] for j in idx]); rows.append(dict(id=i,clip=q["clip"],m=f"AV1 {size} 1/{f} q{crf}",**r,**evaluate(q["x"],q["L"],prof,O,fps),ssim=facessim(S[k],O,q["L"],prof)))
    pd.DataFrame(rows).to_csv(ROOT/f"results/test4_av1_{k0}.csv",index=False)
print("done",len(rows))
