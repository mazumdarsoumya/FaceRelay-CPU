"""The 43 CREMA-D actors that no earlier step used. Corpus name here: crema2.
usage: people.py audit   (reads names and local folders only)   |   people.py fetch   (after the protocol commit)"""
import sys,csv,io,json,hashlib,subprocess; from pathlib import Path; sys.path[:0]=[str(Path(__file__).resolve().parents[1])]
from common import *
import urllib.request,time
from concurrent.futures import ThreadPoolExecutor
B="https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/"; V="https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash/"
def get(u):
    for k in range(5):
        try: return urllib.request.urlopen(u,timeout=60).read()
        except Exception as e: err=e; time.sleep(2*(k+1))
    raise err
def split():
    names=sorted(r["Filename"] for r in csv.DictReader(io.StringIO(get(B+"SentenceFilenames.csv").decode()))); actors=sorted({n[:4] for n in names}); old={m["id"][1:] for m in json.loads((ROOT/"data/manifest_crema.json").read_text())}; return names,actors,old,[a for a in actors if a not in old]
if __name__=="__main__":
    names,actors,old,new=split()
    if sys.argv[1]=="audit":
        D={k:sorted(p.name for p in (ROOT/k).glob("crema*/c*")) for k in ("data","feat")}; P=sorted(p.stem.split("_")[1] for p in (ROOT/"work/profiles").glob("crema*_c*.png")); hit=[(k,x) for k,v in {**D,"work/profiles":P}.items() for x in v if x[1:] in new]; txt=[]
        for f in sorted((ROOT/"results").glob("*.csv")):
            t=f.read_text(errors="ignore"); txt+=[(f.name,a) for a in new if f"\nc{a}," in t or f",c{a}," in t or f"\n{a}_" in t]
        out=dict(actors=len(actors),used=len(old),unused=len(new),unused_ids=new,local_files_of_unused=hit,result_rows_of_unused=txt); (ROOT/"results/external_actor_audit.json").write_text(json.dumps(out,indent=1)); print({k:(v if k!="unused_ids" else len(v)) for k,v in out.items()})
    else:
        jobs=[];man=[]
        for a in new: f=[n for n in names if n.startswith(a)]; s=[f[round(i*(len(f)-1)/10)] for i in range(11)]; man.append((a,len(f),s)); jobs+=[(a,x) for x in s]
        def job(j):
            p=ROOT/f"data/crema2/c{j[0]}"/(j[1]+".flv"); p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists(): p.write_bytes(get(V+j[1]+".flv"))
            return hashlib.sha256(p.read_bytes()).hexdigest()
        with ThreadPoolExecutor(8) as e: h=dict(zip(jobs,e.map(job,jobs)))
        (ROOT/"data/manifest_crema2.json").write_text(json.dumps([dict(corpus="crema2",id=f"c{a}",available=n,files=[dict(name=x+".flv",role="reference" if k==0 else "motion",sha256=h[(a,x)]) for k,x in enumerate(s)]) for a,n,s in man],indent=1)); print("files",len(jobs),"people",len(man))
