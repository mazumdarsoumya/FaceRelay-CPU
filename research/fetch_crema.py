"""CREMA-D (Open Database License): fixed subset by rule. 48 of 91 actors at an even stride; first file is the reference clip, 10 others at an even stride."""
import sys,csv,io,json,hashlib,time,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
out=Path(sys.argv[1])/"crema"; B="https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/"; V="https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash/"
def get(u):
    for k in range(5):
        try: return urllib.request.urlopen(u,timeout=60).read()
        except Exception as e: err=e; time.sleep(2*(k+1))
    raise err
names=sorted(r["Filename"] for r in csv.DictReader(io.StringIO(get(B+"SentenceFilenames.csv").decode()))); actors=sorted({n[:4] for n in names}); pick=[actors[round(i*(len(actors)-1)/47)] for i in range(48)]; jobs=[];man=[]
for a in pick:
    f=[n for n in names if n.startswith(a)]; s=[f[round(i*(len(f)-1)/10)] for i in range(11)]; man.append((a,len(f),s)); jobs+=[(a,x) for x in s]
def job(j):
    p=out/f"c{j[0]}"/(j[1]+".flv"); p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists(): p.write_bytes(get(V+j[1]+".flv"))
    return hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_size
with ThreadPoolExecutor(8) as e: h=dict(zip(jobs,e.map(job,jobs)))
(out.parent/"manifest_crema.json").write_text(json.dumps([dict(corpus="crema",id=f"c{a}",available=n,files=[dict(name=x+".flv",role="reference" if k==0 else "motion",sha256=h[(a,x)][0]) for k,x in enumerate(s)]) for a,n,s in man],indent=1)); print(len(jobs),sum(v[1] for v in h.values())/1e6,"MB",min(v[1] for v in h.values()))
