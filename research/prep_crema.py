import subprocess,sys,json; from common import *
ids=[m["id"] for m in json.loads((ROOT/"data/manifest_crema.json").read_text())]
subprocess.run([sys.executable,str(Path(__file__).resolve().parent/"refs.py"),"crema",",".join(ids)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,check=True)
L=json.loads((ROOT/f"work/profiles/log_crema_{ids[-1]}.json").read_text()); bad=[r for r in L if r["frame"] is None]; print("reference rejected for",len(bad),bad[:3]); print("fallback frames",[(r["id"],r["frame"],r["error"]) for r in L if r["frame"]])
(ROOT/"work/ref_crema.json").write_text(json.dumps([dict(corpus="crema",**r) for r in L if r["frame"] is not None],indent=1))
