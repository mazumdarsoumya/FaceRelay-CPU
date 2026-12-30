"""AV1 through FFmpeg and SVT-AV1 on the CPU: conventional codec, all pixels sent. Whole sessions are coded with low-delay prediction.
Rates count every packet of the stream; the first (key) frame is reported apart, as the portrait is for the avatars."""
from shared import *; import cv2,subprocess,tempfile,resource,time
SETTINGS=[(s,f,q) for s in (128,192,256) for f in (1,2,4) for q in (58,63)]
def encode(F,size,fps,crf,lp=0):
    """returns packet sizes, decoded frames, encode and decode seconds"""
    with tempfile.TemporaryDirectory() as d:
        inp=np.array([cv2.resize(f,(size,size),interpolation=cv2.INTER_AREA) for f in F]) if size!=256 else F; o=f"{d}/a.mkv"; t=time.perf_counter()
        subprocess.run(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{size}x{size}","-r",f"{fps:.5f}","-i","-","-c:v","libsvtav1","-preset","6","-svtav1-params","pred-struct=1"+(f":lp={lp}" if lp else ""),"-crf",str(crf),"-g","100000","-pix_fmt","yuv420p",o],input=inp.tobytes(),check=True,stderr=subprocess.DEVNULL); te=time.perf_counter()-t
        z=np.array([int(v) for v in subprocess.run(["ffprobe","-v","error","-select_streams","v","-show_entries","packet=size","-of","csv=p=0",o],capture_output=True,text=True).stdout.replace(",","").split()]); t=time.perf_counter()
        raw=subprocess.run(["ffmpeg","-v","error",*(["-threads","1"] if lp else []),"-i",o,"-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout; td=time.perf_counter()-t; D=np.frombuffer(raw,np.uint8).reshape(-1,size,size,3); assert len(D)==len(inp)==len(z); return z,D,te,td
def rates(z,f,T):
    n=int(np.ceil(len(z)/max(1,3//f))); return dict(payload=z[1:].sum()*8/T/1000,net=(z[1:].sum()+28*n)*8/T/1000,net_key=(z.sum()+28*n)*8/T/1000,key_bytes=int(z[0]),packets=n/T)
def restore(D,idx,f,size): return np.array([cv2.resize(D[j//f],(256,256),interpolation=cv2.INTER_CUBIC) if size!=256 else D[j//f] for j in idx])
