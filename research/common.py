import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from facerelay_cpu.perception.channels import select_channels
ROOT=Path(__import__("os").environ["FACERELAY_ROOT"])
FULL=[c.name for c in select_channels("FULL",8,8)]
CH=select_channels("EXPRESSION_POSE",6,7); NAMES=[c.name for c in CH]; IX=[FULL.index(n) for n in NAMES]
NE=31
FIT=[f"s{i:02d}" for i in range(1,9)]; SEL=[f"s{i:02d}" for i in range(9,13)]
TESTA=[f"s{i:02d}" for i in range(13,35) if i!=21]; TESTB=[f"a{i:02d}" for i in range(1,25)]
def files(corpus,i):
    man={m["id"]:m for m in json.loads((ROOT/f"data/manifest_{corpus}.json").read_text())}
    return [Path(f["name"]).stem for f in man[i]["files"]]
def load(corpus,i,stem,root="feat"):
    d=np.load(ROOT/root/corpus/i/f"{stem}.npz"); return d
def clips(corpus,i,minimum=50):
    """motion clips (not the reference clip), truncated source files dropped"""
    r=[]
    for s in files(corpus,i)[1:]:
        d=load(corpus,i,s)
        if len(d["x"])>=minimum: r.append((s,d["x"][:,IX].astype(float),d["det"],float(d["fps"])))
    return r
def session(corpus,i):
    c=clips(corpus,i); return np.concatenate([x[1] for x in c]),np.concatenate([x[2] for x in c]),c[0][3]
def refstate(corpus,i):
    d=load(corpus,i,files(corpus,i)[0]); k=REFFRAME.get((corpus,i),0); return d["x"][k,IX].astype(float)
REFFRAME={**{(r["corpus"],r["id"]):r["frame"] for r in [q for g in sorted((ROOT/"work").glob("ref_crema*.json")) for q in json.loads(g.read_text())]},("grid","s22"):15,("ravdess","a01"):5}   # frames accepted by the reference preparation, see work/profiles/log_*.json
