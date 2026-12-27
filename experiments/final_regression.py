"""Fast deterministic validation of the final corrections; no benchmark rerun."""
import json
from itertools import product
from hashlib import sha256
from pathlib import Path
import numpy as np
from quartic import (make,ward,reference,build,certificate,tree_draw,
                     stable_probabilities,select_tree,InvalidTree,metrics,P,DOMAIN)

def require_failure(fn):
    try:fn()
    except InvalidTree as e:return str(e)
    raise AssertionError('invalid input was accepted')

def brute_reference(x,a,K,L,jitter=0):
    z=np.array(list(product(range(len(x)),repeat=L+1)))
    w=a[z[:,0]]*a[z[:,-1]]
    for i in range(L):w*=K[z[:,i],z[:,i+1]]
    w/=w.sum()
    xx=x[z]
    return w@np.stack([(xx*xx+jitter).mean(axis=1),(xx[:,:-1]*xx[:,1:]).mean(axis=1),
                       (xx>0).mean(axis=1)],axis=1)

def main():
    tests={}
    # Nonsymmetric messages against direct enumeration, not a second recursion.
    K=np.array([[.1,.4,.5],[.7,.2,.3],[.05,.8,.9]])
    x=np.array([-1.2,.1,1.7]);a=np.array([.3,.6,.8])
    correct=reference(x,a,K,4,.02);brute=brute_reference(x,a,K,4,.02)
    np.testing.assert_allclose(correct,brute,atol=2e-14,rtol=0)
    tests['nonsymmetric_reference_max_abs_error']=float(np.max(abs(correct-brute)))
    # A second test for the actual nonsymmetric Ward transfer on a small lattice.
    x,a,K,_=make(8,4);C=ward(K,4)
    assert np.max(abs(C-C.T))>0
    correct=reference(x,a,C,4);brute=brute_reference(x,a,C,4)
    np.testing.assert_allclose(correct,brute,atol=2e-14,rtol=0)
    tests['ward_reference_max_abs_error']=float(np.max(abs(correct-brute)))
    # Underflow in raw products, but log-rescaled probability is well defined.
    a0=np.array([1e-250,2e-250]);b0=np.array([3e-250,4e-250])
    assert np.all(a0*b0==0)
    pp=stable_probabilities(a0,b0)
    np.testing.assert_allclose(pp,[3/11,8/11],rtol=1e-12,atol=0)
    tests['underflow_product_probabilities']=pp.tolist()
    tests['structural_zero_probabilities']=stable_probabilities([0,2,1],[2,0,3]).tolist()
    assert tests['structural_zero_probabilities']==[0.,0.,1.]
    for name,v in [('zero',[0.,0.]),('negative',[-1.,2.]),('nonfinite',[np.nan,1.]),('infinity',[np.inf,1.])]:
        tests['reject_categorical_'+name]=require_failure(lambda:stable_probabilities(v))
    # Reject invalid stored normalizer before any division or draw.
    for name,v in [('zero',0.),('negative',-1.),('nonfinite',np.nan),('infinity',np.inf)]:
        root,cache=build(K,4,4);root.A[0,0]=v
        tests['reject_certificate_'+name]=require_failure(lambda:certificate(root,a,cache))
        rng=np.random.default_rng(10);before=json.dumps(rng.bit_generator.state,sort_keys=True)
        tests['reject_draw_'+name]=require_failure(lambda:tree_draw(root,a,x,2,rng))
        assert json.dumps(rng.bit_generator.state,sort_keys=True)==before
    root,cache=build(K,4,4)
    tests['reject_underflow_root']=require_failure(lambda:certificate(root,a*1e-250,cache))
    tests['reject_nonfinite_stored_transfer']=require_failure(
        lambda: certificate(*invalid_transfer(K,a),))  # helper returns root,a,cache
    # Force an invalid compressed candidate; valid exact singleton must be tried.
    def faulty_lossy(K,L,cap):
        v,c=build(K,L,cap)
        if cap<len(K):v.A[0,0]=0.
        return v,c
    root,cache,r,attempts=select_tree(K,4,a,[4],.05,builder=faulty_lossy)
    assert r==len(K) and attempts[0][1] is None
    tests['rejected_candidate_then_exact_fallback']=attempts
    def always_bad(K,L,cap):
        v,c=build(K,L,cap);v.A[0,0]=0.;return v,c
    tests['reject_invalid_exact_fallback']=require_failure(
        lambda:select_tree(K,4,a,[4],.05,builder=always_bad))
    # Small draw sanity check only; not a new performance experiment.
    X=tree_draw(root,a,x,16,np.random.default_rng(44))
    assert X.shape==(16,5) and np.all(np.isfinite(X)) and np.max(abs(X))<=DOMAIN
    tests['valid_fallback_draw_shape']=list(X.shape)
    # Re-evaluate historical accepted candidate deterministically.
    x,a,K,_=make(64,63);r,cache=build(K,63,48);d=certificate(r,a,cache)
    historical=json.loads((P/'quartic_results.json').read_text())
    old=next(v for v in historical['sweep'] if v['cap']==48)
    np.testing.assert_allclose(d['C_weighted'],old['C_weighted'],rtol=1e-9,atol=1e-15)
    tests['cap48_weighted_certificate']=d['C_weighted']
    tests['cap48_bridge_stochasticity']=d['stochasticity']
    # Verify all stored estimates and uncertainty numbers without running chains.
    ref=np.asarray(historical['references']['3.0,512'])
    max_rm=0.;max_ci=0.;max_trace=0.
    for i,row in enumerate(historical['matched']):
        rr=metrics({k:v for k,v in row.items() if k not in ('rmse','max_rmse','ci95','total_s')},ref,np.random.default_rng(987+i))
        max_rm=max(max_rm,float(np.max(abs(np.asarray(rr['rmse'])-row['rmse']))),abs(rr['max_rmse']-row['max_rmse']))
        max_ci=max(max_ci,float(np.max(abs(np.asarray(rr['ci95'])-row['ci95']))))
        if row['method'] in ('MALA','Parallel tempering'):
            path=P/('MALA_trace.npz' if row['method']=='MALA' else 'PT_trace.npz')
            with np.load(path) as z:obs=z['observable'][:row['B']].mean(axis=0)
            max_trace=max(max_trace,float(np.max(abs(obs-np.asarray(row['estimates'])))))
    assert max_rm<1e-13 and max_ci<1e-13 and max_trace<1e-13
    tests['stored_RMSE_max_abs_error']=max_rm
    tests['stored_bootstrap_max_abs_error']=max_ci
    tests['stored_trace_mean_max_abs_error']=max_trace
    tests['preserved_files_sha256']={f:sha256((P/f).read_bytes()).hexdigest() for f in
       ('quartic_results.json','refinement_extra_results.json','spectral_results.json','MALA_trace.npz','PT_trace.npz')}
    tests['status']='passed'
    (P/'final_regression_results.json').write_text(json.dumps(tests,indent=2)+'\n')
    print(json.dumps(tests,indent=2))

def invalid_transfer(K,a):
    root,cache=build(K,4,4);root.C[0,0]=np.inf
    return root,a,cache

if __name__=='__main__':main()
