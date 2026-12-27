"""Measure relative spectral residuals of the actual positive compressed operators."""
import quartic as q
import numpy as np,json
def res(n,L,h,cap):
    _,_,K,_=q.make(n,L,h)
    _,C=q.build(K,L,cap)
    return max(float(np.linalg.norm(v.A-v.C,2)/np.linalg.norm(v.A,2)) for v in C.values() if v.A is not None)
s=[dict(cap=r,relative_spectral=res(64,63,None,r)) for r in [16,32,48,64]]
ref=json.load(open(q.P/'refinement_extra_results.json'))
for v in ref:
    v['relative_spectral']=res(v['n'],v['L'],v['h'],v['selected_cap'])
(q.P/'spectral_results.json').write_text(json.dumps(dict(lattice=s,refinement=ref),indent=2))
