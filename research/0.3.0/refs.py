"""Reference portraits: frame 0 of the reference clip, prepared with the unchanged V2.2 preparation."""
import sys; sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *; import cv2
from facerelay_cpu.renderer.portrait.prepare import prepare_reference
from facerelay_cpu.renderer.portrait.config import PortraitConfig
corpus=sys.argv[1]; size=256; log=[]
for i in sys.argv[2].split(","):
    v=next((ROOT/f"data/{corpus}/{i}").glob(files(corpus,i)[0]+".*")); cap=cv2.VideoCapture(str(v)); fr=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        fr.append(f)
    done=False
    for k in range(0,len(fr),5):
        p=ROOT/f"work/profiles/{corpus}_{i}.png"; cv2.imwrite(str(p),fr[k])
        try:
            r=prepare_reference(p,PortraitConfig(width=size,height=size),use_cache=False); r.profile.save(p.with_suffix(".npz")); done=True; break
        except Exception as e: err=str(e)
    q=p.with_suffix(".jpg"); cv2.imwrite(str(q),cv2.cvtColor(r.profile.texture,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85]) if done else None
    log.append(dict(id=i,frame=k if done else None,prep_ms=r.preparation_ms if done else None,jpeg_bytes=q.stat().st_size if done else None,error=None if done and k==0 else err)); print(log[-1])
(ROOT/f"work/profiles/log_{corpus}_{i}.json").write_text(json.dumps(log,indent=1))
