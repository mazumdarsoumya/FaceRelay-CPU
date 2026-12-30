"""Fetch a fixed, pre-declared subset of GRID (CC BY 4.0) or RAVDESS (CC BY-NC-SA 4.0) by HTTP range requests."""
import sys, json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from remotezip import RemoteZip
out=Path(sys.argv[1]); corpus=sys.argv[2]; n=int(sys.argv[3])
def job(name,rec,zipname,flt):
    d=out/corpus/name; d.mkdir(parents=True,exist_ok=True); err=None
    for attempt in range(4):
        try:
            with RemoteZip(f"https://zenodo.org/api/records/{rec}/files/{zipname}/content") as z:
                names=sorted(x for x in z.namelist() if flt(x))
                # deterministic: first file is the reference clip, the others follow an even stride
                pick=[names[round(i*(len(names)-1)/n)] for i in range(n+1)]
                for x in pick:
                    f=d/Path(x).name
                    if not f.exists() or f.stat().st_size==0: f.write_bytes(z.read(x))
            return name,len(names),[Path(p).name for p in pick]
        except Exception as e: err=repr(e)[:200]
    return name,-1,err
if corpus=="grid":
    jobs=[(f"s{i:02d}",3625687,f"s{i}.zip",lambda x:x.lower().endswith((".mpg",".mpeg")) and "MACOSX" not in x) for i in range(1,35) if i!=21]
else:
    jobs=[(f"a{i:02d}",1188976,f"Video_Speech_Actor_{i:02d}.zip",lambda x:Path(x).name.startswith("01-") and x.endswith(".mp4")) for i in range(1,25)]
with ThreadPoolExecutor(12) as ex: res=list(ex.map(lambda j:job(*j),jobs))
for r in res: print(r[0],r[1],r[2] if r[1]<0 else len(r[2]))
man=[{"corpus":corpus,"id":r[0],"available":r[1],"files":[{"name":f,"role":"reference" if k==0 else "motion","sha256":hashlib.sha256((out/corpus/r[0]/f).read_bytes()).hexdigest()} for k,f in enumerate(r[2])]} for r in res if r[1]>0]
(out/f"manifest_{corpus}.json").write_text(json.dumps(man,indent=1))
