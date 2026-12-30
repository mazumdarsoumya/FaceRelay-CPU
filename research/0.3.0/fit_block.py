from common import *; import time,resource
from facerelay_cpu.block.model import fit_model, BlockModel
t=time.process_time(); M=np.load(ROOT/"work/M_geom.npy"); D=np.diag(np.r_[np.ones(NE)/NE,np.full(3,1/3/15**2)]); alpha=float(sys.argv[1]); out=Path(sys.argv[2])
R=[session("grid",i)[0]-refstate("grid",i) for i in FIT]; W=alpha*M/np.trace(M)+(1-alpha)*D/np.trace(D); t1=time.process_time()
m=fit_model(NAMES,R,W); t2=time.process_time(); m.save(out)
print(json.dumps(dict(frames=sum(map(len,R)),identities=len(R),alpha=alpha,model_id=m.identifier.hex(),fit_cpu_seconds=t2-t1,file_bytes=out.stat().st_size,free_parameters="34x34 transform, integer class map",peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
