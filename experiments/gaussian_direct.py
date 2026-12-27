"""Direct iid calibration for analytically specified Gaussian and mixture targets."""
import json,time
from pathlib import Path
import numpy as np
rng=np.random.default_rng(814)
rows=[]
for d in [32,64,128,256]:
    r,R,B=8,24,2048
    t=time.perf_counter();U=np.linalg.qr(rng.standard_normal((d,r)))[0];mu=np.zeros(d);mu[0]=4.;S=np.eye(d)+9*U@U.T;setup=time.perf_counter()-t
    norm=np.linalg.norm(S,'fro');floor=np.sqrt((np.trace(S)**2+norm**2)/B)/norm
    times=[];errs=[];mix_times=[];mixerr=[]
    for _ in range(R):
        t=time.perf_counter()
        X=rng.normal(size=(B,d))+3*rng.normal(size=(B,r))@U.T
        times.append(time.perf_counter()-t);errs.append(np.linalg.norm(X.T@X/B-S,'fro')/norm)
        t=time.perf_counter()
        k=rng.integers(0,2,size=B)
        X=rng.normal(size=(B,d))+3*rng.normal(size=(B,r))@U.T+(2*k[:,None]-1)*mu
        mix_times.append(time.perf_counter()-t);mixerr.append(abs(k.mean()-.5))
    rows.append(dict(d=d,r=r,B=B,R=R,setup_s=setup,gaussian_s=float(np.median(times)),cov_rmse=float(np.sqrt(np.mean(np.square(errs)))),iid_floor=floor,mixture_s=float(np.median(mix_times)),mode_rmse=float(np.sqrt(np.mean(np.square(mixerr)))),cov_errors=errs,mode_errors=mixerr,gaussian_times=times,mixture_times=mix_times))
p=Path(__file__).resolve().parent/'gaussian_direct_results.json';p.write_text(json.dumps(rows,indent=2))
print([(r['d'],r['gaussian_s'],r['cov_rmse'],r['iid_floor'],r['mixture_s']) for r in rows])
