from quartic import *
from itertools import product
import argparse
def main():
    x,a,K,_=make(8,4)
    full,_=build(K,4,8)
    z=np.array(list(product(range(8),repeat=5)))
    w=a[z[:,0]]*a[z[:,-1]]
    for i in range(4):w*=K[z[:,i],z[:,i+1]]
    p=w/w.sum()
    rows=[]
    for r in [4,6,7,8]:
        v,cache=build(K,4,r);d=certificate(v,a,cache)
        q=(a[z[:,0]]*v.C[z[:,0],z[:,-1]]*a[z[:,-1]])/(a@v.C@a)
        def descend(v,i):
            nonlocal q
            if v.length==1:return
            pl,pr=v.left,v.right;j=i+pl.length;k=i+v.length
            q*=pl.C[z[:,i],z[:,j]]*pr.C[z[:,j],z[:,k]]/v.A[z[:,i],z[:,k]]
            descend(pl,i);descend(pr,j)
        descend(v,0)
        tv=float(.5*np.abs(p-q).sum())
        assert abs(q.sum()-1)<1e-12
        assert tv<=d['C_weighted']+1e-12
        rows.append(dict(rank=r,exact_tv=tv,normalization=float(abs(q.sum()-1)),**d))
    x,a,K,_=make(64,63);dx=2*DOMAIN/64
    gg=reference(x,a,K,63,jitter=dx**2/12)
    gtt=reference(x,a,ward(K,32),63,jitter=dx**2/12)
    root,cache=build(K,63,48);ggp=exact_tree_moments(root,a,x,dx)
    out=dict(toy=rows,grid_reference=gg.tolist(),tree_reference=ggp.tolist(),TT_reference=gtt.tolist(),TT_discrete_bias=(gtt-gg).tolist(),tree_discrete_bias=(ggp-gg).tolist())
    (P/'checks_results.json').write_text(json.dumps(out,indent=2))
    print(out)
def correct_tt_only():
    """Recalculate the affected diagnostic, preserving historical toy timings."""
    path=P/'checks_results.json';out=json.loads(path.read_text())
    x,a,K,_=make(64,63);dx=2*DOMAIN/64
    grid=reference(x,a,K,63,jitter=dx**2/12)
    archived_grid=np.asarray(out['grid_reference'])
    np.testing.assert_allclose(grid,archived_grid,rtol=0,atol=2e-13)
    gtt=reference(x,a,ward(K,32),63,jitter=dx**2/12)
    out['TT_reference']=gtt.tolist()
    out['TT_discrete_bias']=(gtt-archived_grid).tolist()
    path.write_text(json.dumps(out,indent=2))
    print('corrected grouped TT bias:',out['TT_discrete_bias'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--update-tt-only',action='store_true')
    if parser.parse_args().update_tt_only:correct_tt_only()
    else:main()
