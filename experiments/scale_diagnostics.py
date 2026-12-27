import quartic as q, json
x,a,K,scale=q.make(64,63); results=[]
for r in [16,32,48,64]:
    root,cache=q.build(K,63,r)
    results.append(dict(cap=r,scale=float(scale),min_A=min(float(v.A.min()) for v in cache.values() if v.A is not None),max_A=max(float(v.A.max()) for v in cache.values() if v.A is not None),root_Z=float(a@root.C@a)))
(q.P/'scale_results.json').write_text(json.dumps(results,indent=2))
